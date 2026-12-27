"""--merge-opencode-config ingestion + provider merge.

Parses opencode configuration files (json/jsonc) in launch order and
merges them: later files override earlier ones per provider/model.
The ingested schema is minimal by design: provider base URL
(``settings.baseURL``), model-ID keys (``models``), and the
context/reasoning hints present (``limit.context``,
``capabilities.reasoning.supported``). Unknown keys are ignored -
notably ``settings.apiKey`` is NEVER ingested (secrets stay out of
the ingestion result and logs). Malformed or missing files fail fast
with a :class:`~reallms_gateway.config.ConfigError` naming the file.

:func:`merge_providers` turns the ingestion result into FULLY
FIRST-CLASS destinations - providers whose normalized origin matches
a declared destination are ANCHORED to it (no duplicate); unmatched
providers become new ``Destination`` entries appended in merge order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from reallms_gateway.config import ConfigError
from reallms_gateway.gateway import jsonc
from reallms_gateway.gateway.registry import Destination, provider_origin


def ingest_opencode_configs(paths: list[str] | list[Path]) -> dict:  # noqa: PLR0912 -- one validation block per malformed-input class
    """Parse and merge opencode config files in launch order.

    Returns ``{provider: {"base_url": str | None, "models": {model_id:
    hints}}}``. Later files override earlier ones per provider/model
    (per-field: a later file's hint replaces that hint key; absent keys
    are preserved). Raises :class:`ConfigError` naming the offending
    file for missing or malformed input. Every file is read and parsed
    EXACTLY ONCE - no later step re-reads a file, so a file changing or
    vanishing after this pass cannot make a subsequent step fail.
    """
    output: dict[str, dict[str, Any]] = {}
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            raise ConfigError(f"opencode config file not found: {path}")
        try:
            content = path.read_text(encoding="utf-8")
            source = jsonc.loads(content)
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(f"cannot read opencode config {path}: {exc}") from exc
        except (ValueError, RecursionError) as exc:
            # Extreme-depth nesting raises RecursionError (NOT a
            # ValueError subclass) past the scanner's budget - same
            # clean ConfigError naming the file, never a raw traceback
            # at startup.
            raise ConfigError(f"malformed JSON in {path}: {exc}") from exc
        if not isinstance(source, dict):
            raise ConfigError(f"malformed JSON in {path}: root must be an object")
        providers = source.get("providers", {})
        if not isinstance(providers, dict):
            raise ConfigError(
                f"malformed opencode config {path}: 'providers' must be an object"
            )
        for name, entry in providers.items():
            if not isinstance(name, str) or not name or not isinstance(entry, dict):
                raise ConfigError(
                    f"malformed opencode config {path}: 'providers.{name}' must be a named object"
                )
            _valid_scalar(name, "provider name", path)
            # setdefault: a provider named in several files merges
            # per-field - later files replace the hint keys they carry
            # and preserve the ones they do not.
            target = output.setdefault(name, {"base_url": None, "models": {}})
            settings = entry.get("settings")
            if settings is not None and not isinstance(settings, dict):
                raise ConfigError(
                    f"malformed opencode config {path}: 'providers.{name}.settings' must be an object"
                )
            url = settings.get("baseURL") if isinstance(settings, dict) else None
            if url is not None:
                if not isinstance(url, str) or not url:
                    raise ConfigError(
                        f"malformed opencode config {path}: 'providers.{name}.settings.baseURL' must be a non-empty string"
                    )
                _valid_scalar(url, f"'providers.{name}.settings.baseURL'", path)
                target["base_url"] = url
            models = entry.get("models", {})
            if not isinstance(models, dict):
                raise ConfigError(
                    f"malformed opencode config {path}: 'providers.{name}.models' must be an object"
                )
            for model, spec in models.items():
                if not isinstance(model, str) or not model:
                    raise ConfigError(
                        f"malformed opencode config {path}: 'providers.{name}.models' has an empty model-ID key"
                    )
                _valid_scalar(model, f"'providers.{name}.models' model-ID key", path)
                if not isinstance(spec, dict):
                    raise ConfigError(
                        f"malformed opencode config {path}: 'providers.{name}.models.{model}' must be an object"
                    )
                hints = {}
                limit = spec.get("limit")
                context = limit.get("context") if isinstance(limit, dict) else None
                # context <= 0 means "no hint" (bool is not a number)
                if (
                    isinstance(context, int)
                    and not isinstance(context, bool)
                    and context > 0
                ):
                    hints["context"] = context
                caps = spec.get("capabilities")
                reason = caps.get("reasoning") if isinstance(caps, dict) else None
                supported = (
                    reason.get("supported") if isinstance(reason, dict) else None
                )
                if isinstance(supported, bool):
                    hints["reasoning"] = supported
                target["models"].setdefault(model, {}).update(hints)
    return output


def _valid_scalar(value: str, label: str, path: Path) -> None:
    """Refuse a string carrying a lone surrogate (code point
    U+D800..U+DFFF): reachable only via ``\\udXXX`` escapes in the
    JSON input, and no TOML parser can represent one - baking such a
    string would write a config file that cannot load. Same clean
    ConfigError convention as the other ingestion refusals."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ConfigError(
            f"malformed opencode config {path}: {label} contains a lone surrogate; refused"
        ) from None


@dataclass(frozen=True)
class MergeResult:
    """The merge outcome: ``destinations`` are ONLY the NEW merged
    destinations (appended after the declared ones; the caller folds
    them into the effective config), ``merged_ids`` their ids in merge
    order (the bake summary input), ``warnings`` the collision /
    URL-path advisories (names and origins only - sanitized by
    construction), ``dropped`` the provider names the name-collision
    branch discarded (the gateway config wins; the caller excludes
    them from the appended blocks and reports the drop)."""

    destinations: tuple[Destination, ...]
    merged_ids: tuple[str, ...]
    warnings: tuple[str, ...]
    dropped: tuple[str, ...]


def merge_providers(
    destinations: Iterable[Destination], providers: Mapping[str, dict]
) -> MergeResult:
    """Merge ingested opencode providers into FIRST-CLASS destinations.
    For each provider WITH a base URL (dict order = deterministic merge
    order):

    - normalized origin matching a declared destination (or one created
      earlier in this same merge - the candidate-identity rule): NOT a
      new destination; the provider is ANCHORED to it (the caller
      reports the pair);
    - provider name == a declared destination id with a DIFFERENT
      origin: the gateway config WINS - a WARNING in the result, no
      new destination, the name recorded in ``dropped`` (a data
      condition between two config surfaces, not a typo in a safety
      knob: no fail-fast);
    - otherwise: a new ``Destination(id=provider_name, base_url=origin)``
      appended in merge order AFTER the declared destinations.

    Providers without a base URL stay non-candidates (skipped). A base
    URL carrying a NON-STANDARD path (anything other than the empty, root, or ``/v1``
    forms treated as standard) normalizes to the ORIGIN (consistent with declared
    destinations) + a WARNING - the standard ``/v1`` root is lossless
    and warns nothing. A Destination construction failure (invalid id,
    invalid URL) PROPAGATES (fail-fast): the bake caller prints the clean
    ``configuration error:`` message and exits 2 with the original file
    intact (the contract _bake_config documents).
    Identity is the origin either way."""
    declared = list(destinations)
    # The DECLARED origin set stays separate from origins added during
    # this merge: a declared destination's origin keeps its precedence
    # over the merge, and a declared NAME conflict is resolved against
    # the declared config - never absorbed by a sibling the merge just
    # added. Provider order therefore cannot change the outcome.
    declared_origins = {d.base_url for d in declared}
    declared_ids = {d.id for d in declared}
    added_origins = set()
    added, names, notices, dropped = [], [], [], []
    for name, entry in providers.items():
        url = entry.get("base_url")
        if url is None:
            continue  # non-candidate (skipped)
        origin = provider_origin(name, url)
        path = urlsplit(url).path
        if path not in ("", "/", "/v1", "/v1/"):
            # A NON-STANDARD path (anything other than those standard
            # forms) is dropped by origin normalization and NOT
            # reconstructed in request_url, so routing could change -
            # warn. The standard /v1 root is lossless (origin + /v1 ==
            # the ingested URL) and does NOT warn. The warning names
            # the field and the reason and carries the safe normalized
            # origin only - the raw path is never echoed.
            notices.append(
                f"opencode provider {name!r}: base URL carries a path; normalized to origin {origin!r}"
            )
        # Declared-origin precedence: a provider whose origin matches a
        # DECLARED destination is anchored to it (never a new
        # destination), whatever its name.
        if origin in declared_origins:
            continue
        # Declared-name conflict at a different origin: the gateway
        # config wins. Resolved BEFORE any merge into a newly-added
        # sibling, so provider order cannot change the outcome.
        if name in declared_ids:
            notices.append(
                f"opencode provider {name!r}: name collides with a declared destination id at a different base URL; the gateway configuration wins"
            )
            dropped.append(name)
            continue
        # Origin matches a sibling added EARLIER in this same merge: the
        # candidate-identity rule - two providers sharing an unknown
        # origin become ONE destination (this provider merges into the
        # earlier one and adds nothing of its own).
        if origin in added_origins:
            continue
        # Construction failures (invalid id/URL) PROPAGATE.
        added.append(Destination(id=name, base_url=origin))
        names.append(name)
        added_origins.add(origin)
    return MergeResult(tuple(added), tuple(names), tuple(notices), tuple(dropped))
