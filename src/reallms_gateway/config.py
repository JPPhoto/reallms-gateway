"""Validated TOML configuration.

Load with :func:`load_config`: the file must exist, parse, and pass every
validation rule below or a :class:`ConfigError` with a precise message is
raised (fail fast at startup; never serve with a broken configuration).

The single ``[gateway]`` section carries everything: any other section
is rejected as unknown.

Rules enforced here:

- Only the documented sections/options are accepted; unknown sections and
  options are errors (typos must not silently disable safety knobs).
- Relative paths (key files) resolve against the CONFIG FILE's directory,
  never the CWD.
- Secrets are read from the configured files (first nonblank line) and
  are excluded from ``repr``/``str``; they are never logged.
- The upstream key is OPTIONAL for every bind: an exposed bind
  (unspecified 0.0.0.0/::, public IP literal, non-loopback hostname)
  logs a startup WARNING; loopback and private/link-local literals stay
  silent.
- Numeric ranges: ports 1-65535; sizes/quotas positive; timeouts positive.
- The ``[gateway]`` section carries the listen/body knobs (``host``
  default 127.0.0.1, ``port`` default 8083, ``max_request_mib`` default
  16, ``body_read_timeout_seconds`` default 30.0), the destination-call
  timeouts (``connect_timeout_seconds`` default 5.0,
  ``inference_read_timeout_seconds`` default 7200.0), the probe knobs
  (``probe_timeout_seconds`` default 5.0,
  ``heartbeat_interval_seconds`` default 300.0 - the relaxed heartbeat
  over ALL candidates, ``stale_after_seconds`` default 60.0 - the
  request-driven top-up staleness gate; all positive), the degradation
  policy (``degradation_policy``: ``hide`` default - presented-view
  omission - or ``error`` - the operator opt-in chat fail-fast), the
  selection strategy (``selection_policy``: ``precedence`` default,
  ``largest-context``, ``round-robin``; global default) with an optional
  per-presented-model override table (``selection_policy_overrides``:
  presented name -> strategy, ``model_keys`` shape), the Host-header
  defense switch (``host_check`` default true; ``false`` disables the
  unauthenticated-mode Host-header defense - for bridge deployments
  whose published Host can never match the socket's address), the
  logging-verbosity knob (``log_level`` default ``INFO`` - one of
  ``DEBUG``/``INFO``/``WARNING``/``ERROR``/``CRITICAL``, matched
  case-insensitively and normalized to uppercase), the
  ``model_groups`` sub-table (presented name -> pattern), the
  ``destinations`` sub-table
  (``[gateway.destinations.<id>]``: fixed origin ``base_url`` REQUIRED;
  optional ``priority`` / ``api_key_file`` / ``models`` - a seeded list
  of model ids the destination is known to serve (empty hints),
  destinations are uniform
  OpenAI-compatible endpoints), and the credential surface
  (``[gateway.upstream]``: optional global ``api_key_file`` + optional
  ``model_keys`` per-model overrides keyed by presented model name;
  files must exist, secrets from files only, repr/str-excluded).
"""

from __future__ import annotations

import ipaddress
import logging
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from reallms_gateway.gateway.disclosure import DEGRADATION_POLICIES
from reallms_gateway.gateway.mapping import _compile
from reallms_gateway.gateway.policy import SELECTION_POLICIES
from reallms_gateway.gateway.registry import (
    Destination,
    RegistryError,
    normalize_base_url,
    validate_key_bindings,
)

_MIB = 1024 * 1024
_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# Single source of every [gateway] knob default. The listen/body knobs,
# the destination-call timeouts, the probe knobs, the degradation and
# selection policies, the Host-header defense switch, and the logging
# verbosity all live here; load_config reads them so a knob default is
# stated exactly once.
_DEFAULTS = {
    "host": "127.0.0.1",
    "port": 8083,
    "max_request_mib": 16,
    "body_read_timeout_seconds": 30.0,
    "connect_timeout_seconds": 5.0,
    "inference_read_timeout_seconds": 7200.0,
    "probe_timeout_seconds": 5.0,
    "heartbeat_interval_seconds": 300.0,
    "stale_after_seconds": 60.0,
    "degradation_policy": "hide",
    "selection_policy": "precedence",
    "host_check": True,
    "log_level": "INFO",
}
# The accepted [gateway] option set: every defaulted knob plus the
# sub-tables (model_groups / destinations / upstream /
# selection_policy_overrides) that carry no scalar default.
_GATEWAY_KEYS = set(_DEFAULTS) | {
    "model_groups",
    "destinations",
    "upstream",
    "selection_policy_overrides",
}
_DEST_KEYS = {"base_url", "priority", "api_key_file", "models"}
_UPSTREAM_KEYS = {"api_key_file", "model_keys"}
logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """The configuration file is missing, malformed, or invalid."""


@dataclass(frozen=True)
class Config:
    """Validated runtime configuration. Secrets are ``repr``-excluded."""

    host: str
    port: int
    max_request_bytes: int
    body_read_timeout_seconds: float
    # Model groups: presented name -> pattern.
    model_groups: dict[str, str] = field(default_factory=dict)
    # Gateway destinations: id -> validated Destination, in declaration
    # order.
    destinations: dict[str, Destination] = field(default_factory=dict)
    # Destination-call timeouts, credential surface. Secrets are
    # repr-excluded.
    gateway_connect_timeout_seconds: float = 5.0
    gateway_inference_read_timeout_seconds: float = 7200.0
    # Probe scheduler knobs + degradation policy. heartbeat = relaxed
    # background probing over ALL candidates; stale-after = the
    # request-driven top-up staleness gate.
    gateway_probe_timeout_seconds: float = 5.0
    gateway_heartbeat_interval_seconds: float = 300.0
    gateway_stale_after_seconds: float = 60.0
    gateway_degradation_policy: str = "hide"
    # Selection strategy: global default + optional per-presented-model
    # overrides (model_keys shape).
    gateway_selection_policy: str = "precedence"
    gateway_selection_policy_overrides: dict[str, str] = field(default_factory=dict)
    # Host-header defense switch: False disables the unauthenticated-
    # mode Host check (bridge deployments where the published Host can
    # never match the socket's address).
    gateway_host_check: bool = True
    # Logging verbosity (normalized to uppercase: DEBUG, INFO,
    # WARNING, ERROR, CRITICAL).
    gateway_log_level: str = "INFO"
    gateway_upstream_api_key: str | None = field(default=None, repr=False)
    gateway_model_keys: dict[str, str] = field(default_factory=dict, repr=False)


def _unknown(table: dict, allowed: set[str], where: str) -> None:
    """Refuse any option outside the allowed set (typos must not silently
    disable safety knobs); the message names the offenders and the menu."""
    extra = sorted(set(table) - allowed)
    if extra:
        raise ConfigError(
            f"{where}: unknown option(s) {extra}; allowed: {sorted(allowed)}"
        )


def _table(parent: dict, name: str, where: str) -> dict:
    value = parent.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a table")
    return value


def _string(table: dict, key: str, where: str, default=None, required=False) -> str:
    if key not in table:
        if required:
            raise ConfigError(f"{where}: missing required option {key!r}")
        return default
    value = table[key]
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where}.{key}: must be a non-empty string")
    return value


def _number(  # noqa: PLR0913, PLR0917 -- the parameters are the validation dimensions one number knob carries
    table: dict, key: str, where: str, default=None, integer=False, gt=None, ge=None
):
    value = table.get(key, default)
    if key not in table:
        return value
    valid = (
        isinstance(value, int) and not isinstance(value, bool)
        if integer
        else isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    if not valid:
        kind = "integer" if integer else "number"
        raise ConfigError(f"{where}.{key}: must be a {kind}")
    # TOML inf/nan pass the gt/ge checks (inf > 0 is True, comparisons
    # with nan are False-but-not-type-errors) and later crash an
    # int()/float() conversion - reject at validation. (float-only:
    # math.isfinite on a huge int would itself Overflow.)
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(f"{where}.{key}: must be a finite number, got {value}")
    if gt is not None and value <= gt:
        raise ConfigError(f"{where}.{key}: must be > {gt}, got {value}")
    if ge is not None and value < ge:
        raise ConfigError(f"{where}.{key}: must be >= {ge}, got {value}")
    return value


def _path(root: Path, value: str) -> Path:
    # Relative paths resolve against the CONFIG FILE's directory, never
    # the CWD.
    path = Path(value)
    return path if path.is_absolute() else root / path


def _read_key(path: Path, label: str) -> str:
    # First nonblank line of a key file (llama.cpp convention). Secrets
    # come from files only; the value is never logged. Decoding is
    # explicit UTF-8: invalid bytes are a clean ConfigError naming the
    # file (the content is never quoted), never a UnicodeDecodeError
    # escaping the loader in either CLI mode. A byte-order mark is
    # refused too (the destination-key boundary does the same): left
    # in, it would fold into the required key and the key as written
    # in the file could never authenticate.
    if not path.is_file():
        raise ConfigError(f"{label}: key file not found: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"{label}: cannot read key file {path}: {exc}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigError(f"{label}: key file {path} is not valid UTF-8") from None
    if text.startswith("\ufeff"):
        raise ConfigError(f"{label}: key file {path} has a UTF-8 byte-order mark")
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    raise ConfigError(f"{label}: key file {path} has no nonblank line")


def _check_destination_key(path: Path, where: str) -> None:
    # The destination key is sent to the backend as an HTTP header
    # value, so the boundary validates what the request path cannot
    # recover from: a key that does not decode (invalid UTF-8), carries
    # a byte-order mark, or is not ASCII-encodable would fail at
    # request time (HTTP 500). Refuse at load/assembly with a
    # sanitized error - the file CONTENT is never quoted. A blank file
    # is NOT refused here: the request-time fail-closed 503 semantics
    # stay.
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ConfigError(
            f"{where}.api_key_file: cannot read key file {path}: {exc}"
        ) from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigError(
            f"{where}.api_key_file: key file {path} is not valid UTF-8"
        ) from None
    if text.startswith("\ufeff"):
        raise ConfigError(
            f"{where}.api_key_file: key file {path} has a UTF-8 byte-order mark"
        ) from None
    for line in text.splitlines():
        if line.strip():
            key = line.strip()
            try:
                key.encode("ascii")
            except UnicodeEncodeError:
                raise ConfigError(
                    f"{where}.api_key_file: key in {path} is not encodable as an HTTP header value"
                ) from None
            return


def _exposed(host: str) -> bool:
    """True when the bind host is NOT provably local-only.

    IP literals: exposed iff unspecified (0.0.0.0, ::) or a global
    (public) address; loopback, private (RFC1918), and link-local
    literals stay silent - the operator's LAN case must not warn.
    Hostnames: privacy is NOT provable without DNS resolution, so
    anything outside the known loopback name warns (conservative).
    """
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host != "localhost"
    return ip.is_unspecified or ip.is_global


def load_config(path: str | Path) -> Config:  # noqa: PLR0912, PLR0915 -- the loader IS the config schema: one validation block per knob
    """Parse and validate the TOML configuration at ``path``.

    Raises :class:`ConfigError` for anything invalid; the message names the
    offending option. Relative paths resolve against the config file's
    directory.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        # The stdlib message already carries line/column information.
        raise ConfigError(f"malformed TOML in {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        # tomllib decodes the file as UTF-8 first; a stray non-UTF-8
        # byte raises UnicodeDecodeError, which is neither a
        # TOMLDecodeError nor an OSError.
        raise ConfigError(f"config file {path} is not valid UTF-8: {exc}") from exc
    except (ValueError, RecursionError):
        raise ConfigError(
            f"malformed TOML in {path}: value exceeds parser limits"
        ) from None
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root of {path} must be a table")
    # ONE mandatory [gateway] section: any other section is unknown.
    unknown = sorted(set(data) - {"gateway"})
    if unknown:
        raise ConfigError(f"unknown section(s) {unknown}; allowed: gateway")
    if "gateway" not in data:
        raise ConfigError("missing required [gateway] section")
    gateway = _table(data, "gateway", "[gateway]")
    _unknown(gateway, _GATEWAY_KEYS, "[gateway]")
    root = path.resolve().parent

    # model_groups: presented name -> pattern. The pattern is compiled
    # with the EXACT mapping._compile builder at runtime (regex: prefix
    # handling + glob escaping live there - single source); an
    # uncompilable pattern must not load clean and 500 every request at
    # first use.
    groups = gateway.get("model_groups", {})
    if not isinstance(groups, dict):
        raise ConfigError("[gateway.model_groups] must be a table")
    model_groups = {}
    for name, pattern in groups.items():
        if not isinstance(name, str) or not name:
            raise ConfigError(
                "[gateway.model_groups]: presented names must be non-empty strings"
            )
        if not isinstance(pattern, str) or not pattern:
            raise ConfigError(
                f"[gateway.model_groups.{name}]: pattern must be a non-empty string"
            )
        try:
            _compile(pattern)
        except (OverflowError, ValueError):
            # Counts can exceed either the integer digit limit or the
            # regex engine's repetition limit.
            raise ConfigError(
                f"[gateway.model_groups.{name}]: pattern repetition count is out of range"
            ) from None
        except RecursionError:
            raise ConfigError(
                f"[gateway.model_groups.{name}]: pattern nesting is too deep"
            ) from None
        except re.error as exc:
            raise ConfigError(
                f"[gateway.model_groups.{name}]: invalid pattern: {exc}"
            ) from exc
        model_groups[name] = pattern

    # destinations: [gateway.destinations.<id>]. base_url is a REQUIRED
    # fixed origin; priority / api_key_file / models are optional. The
    # models list seeds the registry's known model set (empty hints) so
    # routing and the presented view work before the first probe; a
    # successful probe later REPLACES the set.
    raw_destinations = gateway.get("destinations", {})
    if not isinstance(raw_destinations, dict):
        raise ConfigError("[gateway.destinations] must be a table")
    destinations = {}
    for identity, item in raw_destinations.items():
        where = f"[gateway.destinations.{identity}]"
        if not isinstance(identity, str) or not identity:
            raise ConfigError(
                "[gateway.destinations]: destination ids must be non-empty strings"
            )
        if not isinstance(item, dict):
            raise ConfigError(f"{where}: must be a table")
        _unknown(item, _DEST_KEYS, where)
        url = _string(item, "base_url", where, required=True)
        try:
            url = normalize_base_url(url)
        except RegistryError as exc:
            raise ConfigError(f"{where}.base_url: {exc}") from exc
        priority = _number(item, "priority", where, integer=True, ge=0)
        keyfile = item.get("api_key_file")
        key_path = None
        if keyfile is not None:
            if not isinstance(keyfile, str) or not keyfile:
                raise ConfigError(f"{where}.api_key_file: must be a non-empty string")
            key_path = _path(root, keyfile)
            if not key_path.is_file():
                raise ConfigError(
                    f"{where}.api_key_file: key file not found: {key_path}"
                )
            _check_destination_key(key_path, where)
        models = item.get("models", [])
        if not isinstance(models, list) or any(
            not isinstance(m, str) or not m for m in models
        ):
            raise ConfigError(
                f"{where}.models: model ids must be a list of non-empty strings"
            )
        try:
            destinations[identity] = Destination(
                identity, url, priority, key_path, tuple(models)
            )
        except RegistryError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
    try:
        validate_key_bindings(destinations.values())
    except RegistryError as exc:
        raise ConfigError(f"[gateway.destinations]: {exc}") from exc

    # Destination-call + probe + body-read timeouts: all positive, each
    # default stated once in _DEFAULTS (read inline here).
    timeouts = {}
    for name, default in (
        ("connect_timeout_seconds", 5.0),
        ("inference_read_timeout_seconds", 7200.0),
        ("probe_timeout_seconds", 5.0),
        ("heartbeat_interval_seconds", 300.0),
        ("stale_after_seconds", 60.0),
        ("body_read_timeout_seconds", 30.0),
    ):
        value = _number(gateway, name, "[gateway]", default, gt=0)
        try:
            timeouts[name] = float(value)
        except OverflowError:
            # An oversized integer overflows float() at conversion -
            # validate the CONVERTED value here, not downstream.
            raise ConfigError(
                f"[gateway].{name}: too large to convert to seconds"
            ) from None
    # Degradation policy: "hide" default; "error" is the operator
    # opt-in fail-fast. Values validated against the disclosure module's
    # menu (single source of truth).
    degradation = _string(gateway, "degradation_policy", "[gateway]", "hide")
    if degradation not in DEGRADATION_POLICIES:
        raise ConfigError(
            f"[gateway].degradation_policy: must be one of {DEGRADATION_POLICIES}, got {degradation!r}"
        )
    # Selection strategy: global default + optional per-presented-model
    # overrides (model_keys shape). Values validated against the policy
    # module's menu (single source of truth).
    selection = _string(gateway, "selection_policy", "[gateway]", "precedence")
    if selection not in SELECTION_POLICIES:
        raise ConfigError(
            f"[gateway].selection_policy: must be one of {SELECTION_POLICIES}, got {selection!r}"
        )
    overrides = gateway.get("selection_policy_overrides", {})
    if not isinstance(overrides, dict):
        raise ConfigError("[gateway.selection_policy_overrides] must be a table")
    for model, strategy in overrides.items():
        if (
            not isinstance(model, str)
            or not model
            or not isinstance(strategy, str)
            or not strategy
        ):
            raise ConfigError(
                "[gateway.selection_policy_overrides]: names and strategies must be non-empty strings"
            )
        if strategy not in SELECTION_POLICIES:
            raise ConfigError(
                f"[gateway.selection_policy_overrides.{model}]: must be one of {SELECTION_POLICIES}, got {strategy!r}"
            )
    # Host-header defense switch: TOML booleans only (true/false) -
    # strings and integers are refused.
    host_check = gateway.get("host_check", True)
    if not isinstance(host_check, bool):
        raise ConfigError("[gateway].host_check: must be a boolean")
    # Logging verbosity: matched case-insensitively, normalized to
    # uppercase; the refusal names the option and the allowed values.
    level = _string(gateway, "log_level", "[gateway]", "INFO").upper()
    if level not in _LEVELS:
        raw_level = gateway.get("log_level")
        raise ConfigError(
            f"[gateway].log_level: must be one of {', '.join(_LEVELS)}, got {raw_level!r}"
        )

    # Credential surface: optional GLOBAL key + optional PER-MODEL
    # overrides, keyed by presented model name. Files must exist (fail
    # fast); secrets follow the existing discipline: read from files
    # only (first nonblank line), repr/str-excluded, never logged.
    # Inline keys are rejected as unknown options.
    upstream = gateway.get("upstream", {})
    if not isinstance(upstream, dict):
        raise ConfigError("[gateway.upstream] must be a table")
    _unknown(upstream, _UPSTREAM_KEYS, "[gateway.upstream]")
    global_key = None
    if upstream.get("api_key_file") is not None:
        value = upstream["api_key_file"]
        if not isinstance(value, str) or not value:
            raise ConfigError(
                "[gateway.upstream].api_key_file: must be a non-empty string"
            )
        global_key = _read_key(_path(root, value), "gateway.upstream.api_key_file")
    model_keys = upstream.get("model_keys", {})
    if not isinstance(model_keys, dict):
        raise ConfigError("[gateway.upstream.model_keys] must be a table")
    resolved_keys = {}
    for model, filename in model_keys.items():
        if (
            not isinstance(model, str)
            or not model
            or not isinstance(filename, str)
            or not filename
        ):
            raise ConfigError(
                f"[gateway.upstream.model_keys.{model}]: must be a non-empty string"
            )
        resolved_keys[model] = _read_key(
            _path(root, filename), f"gateway.upstream.model_keys.{model}"
        )

    # Listen/body knobs.
    host = _string(gateway, "host", "[gateway]", "127.0.0.1")
    port = _number(gateway, "port", "[gateway]", 8083, integer=True)
    if not 1 <= port <= 65535:  # noqa: PLR2004 -- 65535 is the TCP port maximum
        raise ConfigError(f"[gateway].port: must be 1-65535, got {port}")
    mib = _number(gateway, "max_request_mib", "[gateway]", 16, gt=0)
    try:
        max_request_bytes = int(mib * _MIB)
    except OverflowError:
        # A huge float makes the byte product infinite: int() of it
        # overflows - validate the CONVERTED value here.
        raise ConfigError(
            "[gateway].max_request_mib: too large to convert to bytes"
        ) from None
    # The upstream key is OPTIONAL for every bind; an exposed bind logs
    # a startup WARNING instead. load_config runs at CLI startup AND at
    # SIGHUP reload - both are startup moments for the effective config,
    # so both warn.
    if _exposed(host):
        logger.warning(
            "[gateway].host %s is an exposed bind address: the gateway may be reachable beyond this machine. Consider [gateway.upstream].api_key_file to require a client credential, or bind a loopback/private address.",
            host,
        )
    # Turning the Host-header defense off is an explicit decision:
    # warn on every load (startup AND SIGHUP reload).
    if not host_check:
        logger.warning(
            "[gateway].host_check is false: the Host-header defense is OFF - unauthenticated mode accepts any Host (the DNS-rebinding defense is disabled). Intended for firewall-protected LAN deployments only."
        )
    return Config(
        host=host,
        port=port,
        max_request_bytes=max_request_bytes,
        body_read_timeout_seconds=timeouts["body_read_timeout_seconds"],
        model_groups=model_groups,
        destinations=destinations,
        gateway_connect_timeout_seconds=timeouts["connect_timeout_seconds"],
        gateway_inference_read_timeout_seconds=timeouts[
            "inference_read_timeout_seconds"
        ],
        gateway_probe_timeout_seconds=timeouts["probe_timeout_seconds"],
        gateway_heartbeat_interval_seconds=timeouts["heartbeat_interval_seconds"],
        gateway_stale_after_seconds=timeouts["stale_after_seconds"],
        gateway_degradation_policy=degradation,
        gateway_selection_policy=selection,
        gateway_selection_policy_overrides=dict(overrides),
        gateway_host_check=host_check,
        gateway_log_level=level,
        gateway_upstream_api_key=global_key,
        gateway_model_keys=resolved_keys,
    )
