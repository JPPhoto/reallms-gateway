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
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_MIB = 1024 * 1024
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

logger = logging.getLogger(__name__)

_GATEWAY_DEFAULTS = {
    # Listen/body knobs.
    "host": "127.0.0.1",
    "port": 8083,
    "max_request_mib": 16,
    "body_read_timeout_seconds": 30.0,
    # Destination-call timeouts: failover-friendly connect; generous
    # inference read.
    "connect_timeout_seconds": 5.0,
    "inference_read_timeout_seconds": 7200.0,
    # Probe scheduler knobs: advisory probing only (never gates
    # admission). Two-speed probing: the relaxed heartbeat + the
    # request-driven top-up staleness gate.
    "probe_timeout_seconds": 5.0,
    "heartbeat_interval_seconds": 300.0,
    "stale_after_seconds": 60.0,
    # Presented-view degradation: "hide" (default) omits
    # all-probed-down entries; "error" is the operator opt-in chat
    # fail-fast.
    "degradation_policy": "hide",
    # Selection strategy: global default; "precedence" = selection
    # order verbatim (default pass-through).
    "selection_policy": "precedence",
    # Host-header defense switch: True keeps the unauthenticated-mode
    # Host check armed; False turns it off (bridge deployments where
    # the published Host can never match the socket's address).
    "host_check": True,
    # Logging verbosity: one of DEBUG, INFO, WARNING, ERROR,
    # CRITICAL (matched case-insensitively, normalized to uppercase).
    "log_level": "INFO",
}
_GATEWAY_OPTIONS = frozenset(_GATEWAY_DEFAULTS) | {
    "model_groups", "destinations", "upstream",
    "selection_policy_overrides",
}
_UPSTREAM_OPTIONS = frozenset({"api_key_file", "model_keys"})
_DESTINATION_OPTIONS = frozenset({
    "base_url", "priority", "api_key_file", "models",
})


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
    gateway_selection_policy_overrides: dict[str, str] = \
        field(default_factory=dict)
    # Host-header defense switch: False disables the unauthenticated-
    # mode Host check (bridge deployments where the published Host can
    # never match the socket's address).
    gateway_host_check: bool = True
    # Logging verbosity (normalized to uppercase: DEBUG, INFO,
    # WARNING, ERROR, CRITICAL).
    gateway_log_level: str = "INFO"
    gateway_upstream_api_key: str | None = field(repr=False, default=None)
    gateway_model_keys: dict[str, str] = field(repr=False,
                                               default_factory=dict)


# -- small validation helpers -------------------------------------------------


def _table(data: dict, name: str) -> dict:
    if name not in data:
        raise ConfigError(f"missing required [{name}] section")
    table = data[name]
    if not isinstance(table, dict):
        raise ConfigError(f"[{name}] must be a table")
    return table


def _no_unknown_keys(table: dict, allowed: frozenset, where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(
            f"{where}: unknown option(s) {unknown}; allowed: "
            f"{sorted(allowed)}")


def _number(table: dict, key: str, where: str, *, required: bool,
            default=None, integer: bool = False, gt=None, ge=None):
    if key not in table:
        if required:
            raise ConfigError(f"{where}: missing required option {key!r}")
        return default
    value = table[key]
    if integer:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConfigError(f"{where}.{key}: must be an integer")
    else:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ConfigError(f"{where}.{key}: must be a number")
    # TOML inf/nan pass the gt/ge checks (inf > 0 is True, comparisons
    # with nan are False-but-not-type-errors) and later crash an
    # int()/float() conversion - reject at validation.
    # (float-only: math.isfinite on a huge int would itself Overflow.)
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(
            f"{where}.{key}: must be a finite number, got {value}")
    if gt is not None and not value > gt:
        raise ConfigError(f"{where}.{key}: must be > {gt}, got {value}")
    if ge is not None and not value >= ge:
        raise ConfigError(f"{where}.{key}: must be >= {ge}, got {value}")
    return value


def _string(table: dict, key: str, where: str, *, required: bool,
            default=None) -> str:
    if key not in table:
        if required:
            raise ConfigError(f"{where}: missing required option {key!r}")
        return default
    value = table[key]
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where}.{key}: must be a non-empty string")
    return value


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _read_api_key(path: Path, what: str) -> str:
    if not path.is_file():
        raise ConfigError(f"{what}: key file not found: {path}")
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise ConfigError(f"{what}: cannot read key file {path}: {exc}") \
            from exc
    for line in lines:
        key = line.strip()
        if key:
            return key
    raise ConfigError(f"{what}: key file {path} has no nonblank line")


def _bind_is_exposed(host: str) -> bool:
    """True when the bind host is NOT provably local-only.

    IP literals: exposed iff unspecified (0.0.0.0, ::) or a global
    (public) address; loopback, private (RFC1918), and link-local
    literals stay silent - the operator's LAN case must not warn.
    Hostnames: privacy is NOT provable without DNS resolution, so
    anything outside the known loopback set warns (conservative).
    """
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host not in _LOOPBACK_HOSTS
    return ip.is_unspecified or ip.is_global


# -- loading -------------------------------------------------------------------


def load_config(path: str | Path) -> Config:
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
        raise ConfigError(
            f"config file {path} is not valid UTF-8: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"config root of {path} must be a table")
    unknown_sections = sorted(set(data) - {"gateway"})
    if unknown_sections:
        raise ConfigError(
            f"unknown section(s) {unknown_sections}; allowed: gateway")

    base = path.resolve().parent
    gateway = _table(data, "gateway")
    _no_unknown_keys(gateway, _GATEWAY_OPTIONS, "[gateway]")

    model_groups: dict[str, str] = {}
    destinations: dict[str, Destination] = {}
    gateway_upstream_api_key: str | None = None
    gateway_model_keys: dict[str, str] = {}
    gateway_selection_policy_overrides: dict[str, str] = {}
    groups = gateway.get("model_groups")
    if groups is not None:
        if not isinstance(groups, dict):
            raise ConfigError(
                "[gateway.model_groups] must be a table")
        for name, pattern in groups.items():
            if not isinstance(name, str) or not name:
                raise ConfigError(
                    "[gateway.model_groups]: presented names must be "
                    "non-empty strings")
            if not isinstance(pattern, str) or not pattern:
                raise ConfigError(
                    f"[gateway.model_groups.{name}]: pattern must be "
                    f"a non-empty string")
            try:
                # Fail-fast invariant: compile the EXACT pattern
                # mapping._compile builds at runtime (the regex: prefix
                # handling + glob escaping live there - single source).
                # An uncompilable pattern must not load clean and 500
                # every request at first use.
                _compile(pattern)
            except re.error as exc:
                raise ConfigError(
                    f"[gateway.model_groups.{name}]: invalid pattern: "
                    f"{exc}") from exc
            model_groups[name] = pattern

    dest_table = gateway.get("destinations")
    if dest_table is not None:
        if not isinstance(dest_table, dict):
            raise ConfigError(
                "[gateway.destinations] must be a table")
        for dest_id, entry in dest_table.items():
            where = f"[gateway.destinations.{dest_id}]"
            if not isinstance(dest_id, str) or not dest_id:
                raise ConfigError(
                    "[gateway.destinations]: destination ids must be "
                    "non-empty strings")
            if not isinstance(entry, dict):
                raise ConfigError(f"{where}: must be a table")
            _no_unknown_keys(entry, _DESTINATION_OPTIONS, where)
            base_url = _string(entry, "base_url", where, required=True)
            try:
                normalized = normalize_base_url(base_url)
            except RegistryError as exc:
                raise ConfigError(
                    f"{where}.base_url: {exc}") from exc
            priority = _number(entry, "priority", where, required=False,
                               default=None, integer=True, ge=0)
            api_key_file: Path | None = None
            key_file = entry.get("api_key_file")
            if key_file is not None:
                if not isinstance(key_file, str) or not key_file:
                    raise ConfigError(
                        f"{where}.api_key_file: must be a non-empty "
                        f"string")
                api_key_file = _resolve(base, key_file)
                if not api_key_file.is_file():
                    raise ConfigError(
                        f"{where}.api_key_file: key file not found: "
                        f"{api_key_file}")
            # Optional seeded model set: the list of model ids the
            # destination is known to serve (empty hints). It seeds the
            # registry's known model set so routing and the presented
            # view work before the first probe; a successful probe
            # later REPLACES the set.
            models: tuple[str, ...] = ()
            raw_models = entry.get("models")
            if raw_models is not None:
                if not isinstance(raw_models, list):
                    raise ConfigError(
                        f"{where}.models: must be a list of model ids")
                for model_id in raw_models:
                    if not isinstance(model_id, str) or not model_id:
                        raise ConfigError(
                            f"{where}.models: model ids must be "
                            f"non-empty strings")
                models = tuple(raw_models)
            try:
                destinations[dest_id] = Destination(
                    id=dest_id,
                    base_url=normalized,
                    priority=priority,
                    api_key_file=api_key_file,
                    models=models)
            except RegistryError as exc:
                raise ConfigError(f"{where}: {exc}") from exc

    gateway_connect_timeout = _number(
        gateway, "connect_timeout_seconds", "[gateway]",
        required=False, gt=0,
        default=_GATEWAY_DEFAULTS["connect_timeout_seconds"])
    gateway_inference_read_timeout = _number(
        gateway, "inference_read_timeout_seconds", "[gateway]",
        required=False, gt=0,
        default=_GATEWAY_DEFAULTS["inference_read_timeout_seconds"])
    # Probe knobs (two-speed probing): advisory probing, positive only.
    gateway_probe_timeout = _number(
        gateway, "probe_timeout_seconds", "[gateway]",
        required=False, gt=0,
        default=_GATEWAY_DEFAULTS["probe_timeout_seconds"])
    gateway_heartbeat_interval = _number(
        gateway, "heartbeat_interval_seconds", "[gateway]",
        required=False, gt=0,
        default=_GATEWAY_DEFAULTS["heartbeat_interval_seconds"])
    gateway_stale_after = _number(
        gateway, "stale_after_seconds", "[gateway]",
        required=False, gt=0,
        default=_GATEWAY_DEFAULTS["stale_after_seconds"])
    # Degradation policy: "hide" default; "error" is the operator
    # opt-in fail-fast.
    gateway_degradation_policy = _string(
        gateway, "degradation_policy", "[gateway]", required=False,
        default=_GATEWAY_DEFAULTS["degradation_policy"])
    if gateway_degradation_policy not in DEGRADATION_POLICIES:
        raise ConfigError(
            "[gateway].degradation_policy: must be one of "
            f"{DEGRADATION_POLICIES}, got "
            f"{gateway_degradation_policy!r}")
    # Selection strategy: global default + optional per-presented-model
    # overrides (model_keys shape). Values validated against the policy
    # module's menu (single source of truth).
    gateway_selection_policy = _string(
        gateway, "selection_policy", "[gateway]", required=False,
        default=_GATEWAY_DEFAULTS["selection_policy"])
    if gateway_selection_policy not in SELECTION_POLICIES:
        raise ConfigError(
            "[gateway].selection_policy: must be one of "
            f"{SELECTION_POLICIES}, got {gateway_selection_policy!r}")
    overrides_table = gateway.get("selection_policy_overrides")
    if overrides_table is not None:
        if not isinstance(overrides_table, dict):
            raise ConfigError(
                "[gateway.selection_policy_overrides] must be a table")
        for presented, strategy in overrides_table.items():
            if not isinstance(presented, str) or not presented:
                raise ConfigError(
                    "[gateway.selection_policy_overrides]: presented "
                    "names must be non-empty strings")
            if not isinstance(strategy, str) or not strategy:
                raise ConfigError(
                    f"[gateway.selection_policy_overrides.{presented}]:"
                    " must be a non-empty string")
            if strategy not in SELECTION_POLICIES:
                raise ConfigError(
                    f"[gateway.selection_policy_overrides.{presented}]:"
                    f" must be one of {SELECTION_POLICIES}, got "
                    f"{strategy!r}")
            gateway_selection_policy_overrides[presented] = strategy
    # Host-header defense switch: TOML booleans only (true/false) -
    # strings and integers are refused.
    host_check = gateway.get("host_check", True)
    if not isinstance(host_check, bool):
        raise ConfigError(
            "[gateway].host_check: must be a boolean")
    # Logging verbosity: matched case-insensitively, normalized to
    # uppercase; the refusal names the option and the allowed values.
    raw_log_level = _string(
        gateway, "log_level", "[gateway]", required=False,
        default=_GATEWAY_DEFAULTS["log_level"])
    gateway_log_level = raw_log_level.upper()
    if gateway_log_level not in _LOG_LEVELS:
        raise ConfigError(
            "[gateway].log_level: must be one of "
            f"{', '.join(_LOG_LEVELS)}, got {raw_log_level!r}")
    # Credential surface: optional GLOBAL key + optional
    # PER-MODEL overrides, keyed by presented model name. Files must
    # exist (fail fast); secrets follow the existing discipline: read
    # from files only (first nonblank line), repr/str-excluded, never
    # logged. Inline keys are rejected as unknown options.
    upstream = gateway.get("upstream")
    if upstream is not None:
        if not isinstance(upstream, dict):
            raise ConfigError("[gateway.upstream] must be a table")
        _no_unknown_keys(upstream, _UPSTREAM_OPTIONS,
                         "[gateway.upstream]")
        key_file = upstream.get("api_key_file")
        if key_file is not None:
            if not isinstance(key_file, str) or not key_file:
                raise ConfigError(
                    "[gateway.upstream].api_key_file: must be a "
                    "non-empty string")
            gateway_upstream_api_key = _read_api_key(
                _resolve(base, key_file),
                "gateway.upstream.api_key_file")
        model_keys_table = upstream.get("model_keys")
        if model_keys_table is not None:
            if not isinstance(model_keys_table, dict):
                raise ConfigError(
                    "[gateway.upstream.model_keys] must be a table")
            for presented, key_file in model_keys_table.items():
                if not isinstance(presented, str) or not presented:
                    raise ConfigError(
                        "[gateway.upstream.model_keys]: presented names "
                        "must be non-empty strings")
                if not isinstance(key_file, str) or not key_file:
                    raise ConfigError(
                        f"[gateway.upstream.model_keys.{presented}]: "
                        "must be a non-empty string")
                gateway_model_keys[presented] = _read_api_key(
                    _resolve(base, key_file),
                    f"gateway.upstream.model_keys.{presented}")

    # Listen/body knobs.
    host = _string(gateway, "host", "[gateway]", required=False,
                   default=_GATEWAY_DEFAULTS["host"])
    port = _number(gateway, "port", "[gateway]", required=False,
                   default=_GATEWAY_DEFAULTS["port"], integer=True)
    if not 1 <= port <= 65535:
        raise ConfigError(f"[gateway].port: must be 1-65535, got {port}")
    max_request_mib = _number(gateway, "max_request_mib", "[gateway]",
                              required=False,
                              default=_GATEWAY_DEFAULTS["max_request_mib"],
                              gt=0)
    # The request body-read deadline is a validated knob, not a derived
    # constant (slowloris dribble bound).
    body_read_timeout = _number(
        gateway, "body_read_timeout_seconds", "[gateway]",
        required=False,
        default=_GATEWAY_DEFAULTS["body_read_timeout_seconds"], gt=0)
    # The upstream key is OPTIONAL for every bind; an exposed bind logs
    # a startup WARNING instead. load_config runs at CLI startup AND at
    # SIGHUP reload - both are startup moments for the effective config,
    # so both warn.
    if _bind_is_exposed(host):
        logger.warning(
            "[gateway].host %s is an exposed bind address: the gateway "
            "may be reachable beyond this machine. Consider "
            "[gateway.upstream].api_key_file to require a client "
            "credential, or bind a loopback/private address.", host)
    # Turning the Host-header defense off is an explicit decision:
    # warn on every load (startup AND SIGHUP reload).
    if not host_check:
        logger.warning(
            "[gateway].host_check is false: the Host-header defense is "
            "OFF - unauthenticated mode accepts any Host (the "
            "DNS-rebinding defense is disabled). Intended for "
            "firewall-protected LAN deployments only.")

    return Config(
        host=host,
        port=port,
        max_request_bytes=int(max_request_mib * _MIB),
        body_read_timeout_seconds=float(body_read_timeout),
        model_groups=model_groups,
        destinations=destinations,
        gateway_connect_timeout_seconds=float(gateway_connect_timeout),
        gateway_inference_read_timeout_seconds=float(
            gateway_inference_read_timeout),
        gateway_probe_timeout_seconds=float(gateway_probe_timeout),
        gateway_heartbeat_interval_seconds=float(gateway_heartbeat_interval),
        gateway_stale_after_seconds=float(gateway_stale_after),
        gateway_degradation_policy=gateway_degradation_policy,
        gateway_selection_policy=gateway_selection_policy,
        gateway_selection_policy_overrides=(
            gateway_selection_policy_overrides),
        gateway_host_check=host_check,
        gateway_log_level=gateway_log_level,
        gateway_upstream_api_key=gateway_upstream_api_key,
        gateway_model_keys=gateway_model_keys,
    )
