"""Entry point: ``python -m reallms_gateway``.

Two modes: SERVE (the default) starts exactly ONE ASGI worker
(uvicorn.run with an app object never spawns extra workers) and fails
fast on invalid configuration; BAKE-AND-EXIT (``--merge-opencode-config``)
merges the opencode files into the config file on disk and exits
WITHOUT serving. Secrets are never logged; logging stays at
method/path/status granularity.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import stat
import sys
import tempfile
from dataclasses import replace
from pathlib import Path


def _candidates_by_model(registry, groups, live_health=False):
    """Enumerate the presented models from the registry's known model
    space (the same source as the presented view), each with its
    candidates in EFFECTIVE selection order. Every candidate is a
    destination - provenance reads "declared" uniformly.
    ``live_health`` False (the startup view): every candidate renders
    as never probed; True (the refreshed view): each candidate's
    CURRENT probe state from the registry."""
    from reallms_gateway.gateway.disclosure import CandidateSummary
    from reallms_gateway.gateway.mapping import append_presented

    presented_order: list[str] = []
    for candidate in registry.candidates():
        append_presented(presented_order, candidate.models, groups)
    candidates_by_model: dict[str, tuple[CandidateSummary, ...]] = {}
    for presented in presented_order:
        summaries = []
        for candidate in registry.select_candidates(presented, groups):
            summaries.append(CandidateSummary(
                source=candidate.source,
                # Uniform provenance - all candidates are destinations.
                provenance="declared",
                priority=candidate.destination.priority,
                health=(registry.health(candidate.base_url).state
                        if live_health else "unknown")))
        candidates_by_model[presented] = tuple(summaries)
    return candidates_by_model


def _disclosure_inputs(config, registry):
    """Config + registry -> DisclosureInputs: names and structure
    only - never key material (the renderer sanitizes by
    construction). The candidate enumeration is the shared
    :func:`_candidates_by_model` (startup view: never probed)."""
    from reallms_gateway.gateway.disclosure import DisclosureInputs

    groups = config.model_groups
    return DisclosureInputs(
        model_groups=groups,
        candidates_by_model=_candidates_by_model(registry, groups),
        probe_timeout_seconds=config.gateway_probe_timeout_seconds,
        heartbeat_interval_seconds=config.gateway_heartbeat_interval_seconds,
        stale_after_seconds=config.gateway_stale_after_seconds,
        degradation_policy=config.gateway_degradation_policy,
        global_key_configured=config.gateway_upstream_api_key is not None,
        override_models=tuple(config.gateway_model_keys),
        # Selection strategy: strategy NAMES only - sanitized by
        # construction (config parse validated both knobs).
        selection_policy=config.gateway_selection_policy,
        selection_policy_overrides=(
            config.gateway_selection_policy_overrides),
        host_check=config.gateway_host_check)


def _selection_policies(config):
    """Strategy instances for the gateway assembly: the effective
    strategy per presented-model name is ``overrides.get(name,
    global)``; ONE round-robin instance is built PER NAME (state
    isolation: two groups rotate independently), while
    ``precedence``/``largest-context`` are stateless (the factory
    returns the same shareable object). The union of model-group names
    and override keys covers pass-through presented IDs too. Unknown
    strategy names cannot reach here: config parse validates both
    knobs (fail-fast)."""
    from reallms_gateway.gateway.policy import build_selection_policy

    global_name = config.gateway_selection_policy
    overrides = config.gateway_selection_policy_overrides
    names = dict.fromkeys([*config.model_groups, *overrides])
    policies = {name: build_selection_policy(
        overrides.get(name, global_name)) for name in names}
    return build_selection_policy(global_name), policies


def _label_presented(label: str | None, groups) -> frozenset:
    """Inverse of the scheduler's ``_model_set_label`` (the sole
    producer of model-set event labels): the presented names of the
    OLD model set, so a model-set change reports a presented-view
    consequence only when one exists. Model ids containing ", " would
    confuse the label itself - bounded by the label format."""
    if not label or label == "(empty)":
        return frozenset()
    from reallms_gateway.gateway.mapping import map_model
    return frozenset(map_model(model_id, groups)
                     for model_id in label.split(", "))


def _view_consequence(registry, groups, event) -> str | None:
    """Presented-view consequence for one event: the presented models
    the event's candidate CURRENTLY serves (model-group mapping over
    its current known model set). None = nothing to report: no such
    candidate, it serves no presented model, or - for model_set_change
    - the presented view did not change."""
    from reallms_gateway.gateway.mapping import map_model

    candidate = next((c for c in registry.candidates()
                      if c.source == event.target), None)
    if candidate is None:
        return None
    presented = sorted({map_model(model_id, groups)
                        for model_id in candidate.models})
    if not presented:
        return None
    if event.kind == "model_set_change" \
            and set(presented) == _label_presented(event.old_state,
                                                    groups):
        return None  # model set changed, presented view did not
    return ", ".join(presented) + f" served by {event.target}"


def _delta_moves_view(registry, groups, event) -> bool:
    """Gate: True when the event's capability delta actually moves the
    presented view's capability fields - MIN-window context or
    ANY-truthy thinking (capability_metadata semantics) - for some
    presented model the candidate serves in either world. The OLD
    world is reconstructed exactly from the delta's recorded previous
    model set (``old_models``); every other candidate's contribution
    is unchanged (one candidate is probed per round)."""
    from reallms_gateway.gateway.mapping import map_model
    from reallms_gateway.gateway.probe import capability_metadata

    delta = event.capability_delta
    target = event.target

    def filtered(models, presented):
        return {model_id: hints for model_id, hints in models.items()
                if map_model(model_id, groups) == presented}

    current = registry.candidates()
    target_models = next((c.models for c in current
                          if c.source == target), {})
    old_served = {map_model(m, groups) for m in delta.old_models}
    new_served = {map_model(m, groups) for m in target_models}
    for presented in sorted(old_served | new_served):
        serving = [c for c in current if filtered(c.models, presented)]
        # old world: the event candidate contributes its recorded
        # previous set iff it served `presented` then; everyone else
        # contributes their unchanged current set
        old_sets = ([filtered(delta.old_models, presented)]
                    if presented in old_served else [])
        old_sets += [filtered(c.models, presented) for c in serving
                     if c.source != target]
        if capability_metadata(old_sets) != \
                capability_metadata([filtered(c.models, presented)
                                     for c in serving]):
            return True
    return False


def _availability_sink(registry, groups, *, views: bool = True):
    """Availability event sink factory: enriches each event with its
    presented-view consequence when the event carries none, keeps a
    carried capability delta ONLY when it moves the presented view
    (anti-spam), then renders/logs the availability line and - only
    when that line was warranted - the refreshed candidate view with
    each candidate's CURRENT health. ``views=False`` skips the
    candidate-view render: the event is still enriched and the
    availability line still logs (the reload path dumps the map once
    after its event loop instead). Sanitized by construction:
    consequences and capability clauses carry model names and numbers
    only."""

    def sink(event) -> None:
        if event.consequence is None:
            consequence = _view_consequence(registry, groups, event)
            if consequence is not None:
                event = replace(event, consequence=consequence)
        if event.capability_delta is not None \
                and not _delta_moves_view(registry, groups, event):
            event = replace(event, capability_delta=None)
        if _log_availability_event(event) and views:
            # ACTUAL change logged: refresh the candidate view with
            # each candidate's CURRENT health. The anti-spam gate IS
            # the availability line: no line, no view.
            from reallms_gateway.gateway.disclosure import \
                render_candidate_view
            logging.getLogger(__name__).info(
                render_candidate_view(
                    _candidates_by_model(registry, groups,
                                         live_health=True)))

    return sink


def _log_availability_event(event) -> bool:
    """Availability event sink: render one availability line and log
    it when a line is warranted (None = no ACTUAL change -> silence,
    anti-spam). Returns True when a line was logged. Sanitized by
    construction: names only, never key material."""
    from reallms_gateway.gateway.disclosure import \
        render_availability_change
    line = render_availability_change(event)
    if line is None:
        return False
    logging.getLogger(__name__).info(line)
    return True


def _build_gateway_state(config):
    """One GatewayState from config: the startup AND reload paths
    share this builder (build-then-swap). The registry seeds each
    declared destination's known model set from its ``models`` list, so
    the presented view and routing work before the first probe. The
    probe scheduler is BUILT here but NOT started - the app lifespan
    and the reload coordinate its running state through the holder's
    ``scheduler_started`` flag. Strategy instances are REBUILT per
    call: round-robin rotation state resets on reload (limitation of
    per-name state isolation)."""
    from reallms_gateway.gateway import probe as probe_module
    from reallms_gateway.gateway.registry import DestinationRegistry
    from reallms_gateway.gateway.state import GatewayState

    registry = DestinationRegistry(config.destinations.values())
    selection_policy, policy_overrides = _selection_policies(config)
    scheduler = probe_module.ProbeScheduler(
        registry,
        probe_timeout_seconds=config.gateway_probe_timeout_seconds,
        heartbeat_interval_seconds=config.gateway_heartbeat_interval_seconds,
        stale_after_seconds=config.gateway_stale_after_seconds,
        on_event=_availability_sink(registry, config.model_groups))
    return GatewayState(
        registry=registry,
        groups=dict(config.model_groups),
        degradation_policy=config.gateway_degradation_policy,
        global_api_key=config.gateway_upstream_api_key,
        model_keys=dict(config.gateway_model_keys),
        selection_policy=selection_policy,
        selection_policy_overrides=policy_overrides,
        host_check=config.gateway_host_check,
        scheduler=scheduler)


def _assemble(config_path):
    """The ONE assembly used by startup AND the SIGHUP reload:
    load_config -> :func:`_build_gateway_state`. Failures PROPAGATE:
    startup is fail-fast; the reload caller's fail-safe keeps the old
    state serving. Returns ``(state, config)``."""
    from reallms_gateway.config import load_config

    config = load_config(config_path)
    return _build_gateway_state(config), config


def _make_sighup_handler(state, config_path):
    """SIGHUP handler factory: returns the callable the app lifespan
    registers on the SERVING loop. The handler runs ON the loop
    (``add_signal_handler``), so it only SCHEDULES the reload task -
    no threadsafe bridge (everything on one event loop). Serialization
    (fail-safe choice): each signal chains its reload after the
    previous one, so reloads never overlap and none is lost (a failed
    predecessor never blocks the queue)."""
    chain: list = []  # the latest reload task (serialization anchor)
    log = logging.getLogger(__name__)

    def handler() -> None:
        loop = asyncio.get_running_loop()
        previous = chain[-1] if chain else None

        async def _serialized_reload() -> None:
            if previous is not None:
                try:
                    await previous
                except Exception:
                    pass  # a failed predecessor must not block the queue
            try:
                await _reload_gateway(state, config_path)
            except Exception as exc:
                # Retrieve + log the failure NOW (not at GC) so the
                # LAST chained task's exception is never left
                # unretrieved; also covers post-swap disclosure /
                # availability-line failures (the swap stands, serving
                # unaffected). Type name + message only - never key
                # material.
                log.error("config reload task failed (%s: %s)",
                          type(exc).__name__, exc)

        chain[:] = [loop.create_task(_serialized_reload())]

    return handler


async def _reload_gateway(state, config_path) -> bool:
    """Live reload: build-then-swap, fail-safe (never break a live
    gateway). Sequence: re-run the assembly (load_config - the config
    file ONLY, re-read; ANY error aborts, the OLD state keeps serving
    and the error is logged naming the file; startup stays fail-fast,
    reload never is); rebuild EVERYTHING before any
    swap (registry - seeded model sets included, groups, credentials -
    key files re-read, strategy instances - rotation resets, probe
    scheduler with the new knobs);
    the OLD probe scheduler is stopped only AFTER a committed build (an
    aborted reload never stops it - the fail-safe row keeps the old
    state FULLY serving, probing included); ONE assignment swaps
    ``state.current`` (atomic: no await between build-complete and
    swap); the committed reload re-applies the new config's ``log_level``
    to the whole logging surface (an aborted reload never touches it);
    the replacement scheduler starts only when the previous one
    ran and shutdown has not begun; re-disclose (the SAME sanitized
    renderer behind a one-line reload prefix); availability lines for
    ADDED/REMOVED destinations through a sink bound to the NEW registry
    + groups; the COMPLETE candidate map is logged exactly once after
    the event loop (the live topology is visible on every committed
    reload). In-flight requests keep their admission snapshots (they
    complete on the admitted state). Returns True when the swap
    happened, False on fail-safe retention."""
    from reallms_gateway.config import ConfigError
    from reallms_gateway.gateway.disclosure import (
        AvailabilityEvent, render_startup_policy)

    log = logging.getLogger(__name__)
    try:
        new_state, config = _assemble(config_path)
    except ConfigError as exc:
        # fail-safe: the message names the offending file (config or
        # key file) - sanitized by construction.
        log.error("config reload aborted (%s); keeping the old state",
                  exc)
        return False
    except Exception as exc:
        # any other build failure: the OLD state keeps serving.
        log.error("config reload aborted (%s: %s); keeping the old "
                  "state", type(exc).__name__, exc)
        return False

    old_state = state.current
    was_started = state.scheduler_started
    # Atomic swap: ONE assignment, no await around it - the request
    # path never observes a half-swapped state; requests in flight
    # keep their admitted snapshots and complete on the old state.
    state.current = new_state
    # The build COMMITTED: the new config's log level takes effect
    # (an aborted reload returned above and never touched it).
    _apply_log_level(config.gateway_log_level)
    # keep the holder current for the serve-time gate consumers
    state.log_level = config.gateway_log_level
    # The build COMMITTED - release the OLD scheduler now
    # (task-leak-free). An aborted reload never reaches here: the
    # fail-safe row keeps the old scheduler running (the old state
    # keeps serving WITH probing). The stop is AFTER the swap so the
    # no-await region (build-complete -> swap) stays intact.
    if was_started and old_state.scheduler is not None:
        await old_state.scheduler.stop()
        state.scheduler_started = False
    # Skip the start when shutdown began while this reload was in
    # flight (its local was_started is stale - probe tasks must not
    # spawn post-shutdown); the swap above stays harmless.
    if was_started and new_state.scheduler is not None \
            and not state.shutting_down:
        new_state.scheduler.start()
        state.scheduler_started = True

    # Re-disclosure: the same sanitized renderer, one-line prefix.
    print("config reloaded")
    print(render_startup_policy(_disclosure_inputs(
        config, new_state.registry)))

    # One line per ADDED/REMOVED declared destination through a sink
    # bound to the NEW registry + groups (the consequence enrichment
    # references the NEW state). Removals report before additions
    # (deterministic order). The sink's per-event candidate view is
    # suppressed here: the registry is final before the first event
    # and the loop is synchronous, so every per-event dump would be
    # the same snapshot. Instead the COMPLETE candidate map is logged
    # exactly once after the loop - one dump per committed reload
    # (health as of the swap: unknown until the new scheduler's first
    # round).
    from reallms_gateway.gateway.disclosure import render_candidate_view
    sink = _availability_sink(new_state.registry, new_state.groups,
                              views=False)
    old_ids = {dest.id for dest in old_state.registry.destinations}
    new_ids = {dest.id for dest in new_state.registry.destinations}
    for dest in old_state.registry.destinations:
        if dest.id not in new_ids:
            sink(AvailabilityEvent(target=dest.id, kind="removed",
                                   old_state=None, new_state="removed"))
    for dest in new_state.registry.destinations:
        if dest.id not in old_ids:
            sink(AvailabilityEvent(target=dest.id, kind="registered",
                                   old_state=None, new_state="registered"))
    logging.getLogger(__name__).info(
        render_candidate_view(_candidates_by_model(
            new_state.registry, new_state.groups, live_health=True)))
    return True


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _toml_basic_string(value: str) -> str:
    """A TOML basic string for arbitrary text: raw UTF-8 for every
    Unicode scalar (astral characters included - TOML basic strings
    allow them as-is), the mandatory JSON escapes for control
    characters / quote / backslash (all TOML-valid ``\\uXXXX`` forms),
    and DEL patched to ``\\u007f`` (tomllib rejects a raw 0x7F byte
    and ensure_ascii=False would leave it raw)."""
    return json.dumps(value, ensure_ascii=False) \
        .replace("\x7f", "\\u007f")


def _bake_config(config_path: str, opencode_paths: list[str]) -> int:
    """Bake-and-exit: merge the opencode files into the config file ON
    DISK and exit WITHOUT serving.

    load_config -> the single ingestion pass (each opencode file read
    exactly once) -> merge_providers: UNMATCHED providers (no origin
    match against declared or merge-created destinations, no name
    collision) are appended as ``[gateway.destinations."<id>"]``
    blocks (``base_url`` + seeded ``models``, deduped first-seen; NO
    priority, NO key file); ANCHORED providers (origin matches a
    declared or merge-created destination) are reported, not appended;
    name collisions with declared ids at a different origin are
    dropped (the gateway config wins). WRITE MECHANICS: a text append -
    the original bytes are preserved (comments survive); newline
    hygiene; an atomic temp file in the same directory +
    ``os.replace``; nothing to append leaves the file untouched.
    Failures PROPAGATE (the caller prints the clean "configuration
    error:" message and exits 2 with the original file intact).
    uvicorn NEVER starts in bake mode."""
    from reallms_gateway.config import ConfigError, load_config
    from reallms_gateway.gateway.opencode import (
        ingest_opencode_configs, merge_providers)
    from reallms_gateway.gateway.registry import provider_origin

    config = load_config(config_path)
    ingest = ingest_opencode_configs(list(opencode_paths))
    merged = merge_providers(config.destinations.values(), ingest)

    # Classify every provider WITH a base URL (merge order): the
    # merge-created destinations own the appended blocks, and each
    # block's model list unions every provider mapping to that origin
    # (first-seen order, deduped).
    # Anchored providers (declared or merge-created origin match) are
    # reported only; collision drops are reported by the merge result.
    merged_ids_by_origin = {dest.base_url: dest.id
                            for dest in merged.destinations}
    declared_ids_by_origin = {dest.base_url: dest.id
                              for dest in config.destinations.values()}
    dropped = set(merged.dropped)
    models_by_dest: dict[str, list[str]] = {}
    anchored: list[tuple[str, str]] = []
    for name, entry in ingest.items():
        url = entry.get("base_url")
        if url is None or name in dropped:
            continue
        origin = provider_origin(name, url)
        dest_id = merged_ids_by_origin.get(origin)
        if dest_id is None:
            if origin in declared_ids_by_origin:
                anchored.append((name, declared_ids_by_origin[origin]))
            continue
        models = models_by_dest.setdefault(dest_id, [])
        for model_id in entry.get("models", {}):
            if model_id not in models:
                models.append(model_id)
        if name not in merged.merged_ids:
            # anchored to a merge-created destination (not its creator)
            anchored.append((name, dest_id))

    # Appended blocks in merge order: base_url + seeded models only
    # (the serialized strings are valid TOML basic strings - ids/URLs/
    # model names never break the baked file).
    merged_origins = {dest.id: dest.base_url for dest in merged.destinations}
    blocks: list[str] = []
    for dest_id in merged.merged_ids:
        models = models_by_dest.get(dest_id, [])
        blocks.append(
            f'[gateway.destinations.{_toml_basic_string(dest_id)}]\n'
            f'base_url = {_toml_basic_string(merged_origins[dest_id])}\n'
            f'models = [{", ".join(_toml_basic_string(m) for m in models)}]\n')

    # Summary: appended ids + model counts, anchored pairs, dropped
    # names + warnings (names and origins only - sanitized by
    # construction).
    lines = [f"bake: {len(opencode_paths)} opencode file(s) -> "
             f"{config_path}"]
    if blocks:
        lines.append(f"appended {_plural(len(blocks), 'destination')}:")
        for dest_id in merged.merged_ids:
            lines.append(f"  {dest_id}: "
                         f"{_plural(len(models_by_dest.get(dest_id, ())), 'model')}")
    if anchored:
        lines.append(
            f"anchored {_plural(len(anchored), 'provider')} to an "
            "existing destination:")
        lines.extend(f"  {name} -> {dest_id}" for name, dest_id in anchored)
    if merged.dropped:
        lines.append("dropped "
                     f"{_plural(len(merged.dropped), 'provider')} "
                     "(name collision; gateway config wins): "
                     + ", ".join(merged.dropped))
    for warning in merged.warnings:
        lines.append(f"warning: {warning}")
    if not blocks:
        lines.append("nothing to append; configuration file unchanged")

    # Write: a text append preserving the original bytes. Nothing to
    # append -> the file is NOT touched at all (a second bake with the
    # same inputs is a byte-identical no-op). Otherwise: newline
    # hygiene (complete a dangling last line, one blank line between
    # the original content and the appended blocks) + an atomic write
    # (temp file in the SAME directory + os.replace); any failure
    # removes the temp file and propagates (the caller's exit 2 leaves
    # the original intact). The config path is RESOLVED first: a
    # symlinked --config stays a symlink and the write lands on its
    # target (os.replace onto the link path would replace the link
    # with a regular file and leave the target untouched).
    path = Path(config_path).resolve()
    original = path.read_bytes()
    if blocks:
        append_text = "\n".join(blocks)
        if original:
            lead = "" if original.endswith(b"\n") else "\n"
            append_text = lead + "\n" + append_text
        handle = tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.",
            suffix=".tmp", delete=False)
        try:
            with handle:
                handle.write(original + append_text.encode("utf-8"))
            # The temp file is created 0600 and os.replace carries that
            # mode onto the config - restore the original file's mode
            # so a bake never changes who can read it.
            os.chmod(handle.name, stat.S_IMODE(path.stat().st_mode))
            # Post-write verification gate: the temp file must load
            # exactly the way serve loads the config (TOML + schema +
            # relative-path resolution) BEFORE it replaces the
            # original. Every serialization gap and every concurrent-
            # edit race (a table re-declared by an editor between the
            # merge's read and this write) becomes a clean refusal -
            # the original file stays intact.
            try:
                load_config(handle.name)
            except ConfigError as exc:
                raise ConfigError(
                    f"the baked configuration does not load; refusing "
                    f"to replace {config_path}: {exc}") from None
            os.replace(handle.name, path)
        except (OSError, ConfigError):
            try:
                os.unlink(handle.name)
            except OSError:
                pass  # best-effort cleanup; the refusal propagates
            raise
    print("\n".join(lines))
    return 0


def _apply_log_level(level: str) -> None:
    """Point the root logger AND uvicorn's loggers at the config
    knob's level (normalized uppercase at config parse), with the
    per-request families gated to the DEBUG knob: the httpx request
    traces and the uvicorn access log emit ONLY at log_level=DEBUG -
    at INFO and above they sit at WARNING (silent). Root and the
    uvicorn lifecycle loggers (uvicorn, uvicorn.error, uvicorn.asgi -
    its dictConfig loggers plus the asgi logger Config.configure_logging
    touches) follow the knob verbatim. setLevel re-points the uvicorn
    loggers even after uvicorn's dictConfig ran, so a committed reload
    moves the whole surface. Serve time ALSO passes the knob to
    uvicorn.run - whose configure_logging re-points uvicorn.error /
    uvicorn.access / uvicorn.asgi at the raw knob AFTER this ran; the
    app lifespan re-applies the access gate there, and the httpx gate
    survives serve time (httpx is not a uvicorn logger)."""
    logging.getLogger().setLevel(level)
    # per-request families: the rule lives in ONE place
    # (state.per_request_log_level) - both the assembly and the app
    # lifespan call it, so serve-time and reload cannot diverge
    from reallms_gateway.gateway.state import per_request_log_level
    per_request = per_request_log_level(level)
    logging.getLogger("httpx").setLevel(per_request)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.asgi"):
        logging.getLogger(name).setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(per_request)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reallms-gateway",
        description="OpenAI-compatible gateway for multiple LLM backends "
                    "with policy-based selection and failover")
    parser.add_argument("--config", default="config.toml",
                        help="path to the TOML configuration file")
    parser.add_argument("--merge-opencode-config", action="append",
                        default=None, metavar="FILE",
                        help="opencode config json/jsonc file "
                             "(repeatable; BAKE-AND-EXIT: merges the "
                             "file's providers into the --config file "
                             "on disk and exits without serving; files "
                             "merge in launch order, later files "
                             "override earlier per provider/model)")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from reallms_gateway.config import ConfigError
    from reallms_gateway.gateway.registry import RegistryError

    # BAKE-AND-EXIT mode: --merge-opencode-config given -> merge the
    # files into the config file on disk and exit. uvicorn NEVER starts
    # here. Any failure (bad config/opencode file, invalid provider,
    # write error) leaves the original file intact: the clean
    # "configuration error:" message and exit 2 - never a raw
    # traceback.
    if args.merge_opencode_config:
        try:
            return _bake_config(args.config, args.merge_opencode_config)
        except (ConfigError, RegistryError, OSError) as exc:
            print(f"configuration error: {exc}", file=sys.stderr)
            return 2

    # SERVE mode: ONE assembly - load config, build the state. The
    # full fail-fast error family surfaces here: ConfigError
    # (config/key files) and RegistryError (the assembly path's
    # URL/id refusals - not a ConfigError subclass). Both print a clean
    # "configuration error:" message and exit 2 - never a raw
    # traceback; the reload caller turns any error into the fail-safe
    # abort.
    try:
        snapshot, config = _assemble(args.config)
    except (ConfigError, RegistryError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    # The config knob owns the effective verbosity from here on
    # (default INFO keeps the startup verbosity).
    _apply_log_level(config.gateway_log_level)

    # Gateway assembly + live reload: the state holder is built ONCE
    # (build-then-swap; the reload machinery below rebuilds it on
    # SIGHUP). Single ASGI worker: uvicorn.run with an app object never
    # spawns extra workers.
    from reallms_gateway.gateway.state import AppState
    from reallms_gateway.gateway.upstream import create_gateway_app

    state = AppState(current=snapshot,
                     log_level=config.gateway_log_level)
    # SIGHUP schedules the serialized reload on the serving loop (the
    # app lifespan registers the handler when supported; otherwise
    # config changes require a restart).
    state.on_sighup = _make_sighup_handler(state, args.config)

    # Startup disclosure ONCE (the POLICY, not health state;
    # sanitized by construction). The probe scheduler lives in the
    # state; the app lifespan starts/stops it on the serving event
    # loop (probes are asyncio tasks on that loop: first round
    # immediate, no task leaks).
    from reallms_gateway.gateway.disclosure import \
        render_startup_policy

    print(render_startup_policy(_disclosure_inputs(
        config, state.current.registry)))
    app = create_gateway_app(
        state=state,
        connect_timeout_seconds=config.gateway_connect_timeout_seconds,
        inference_read_timeout_seconds=(
            config.gateway_inference_read_timeout_seconds),
        # The body-size discipline carries the operator's configured
        # values - not the defaults.
        max_request_bytes=config.max_request_bytes,
        body_read_timeout_seconds=config.body_read_timeout_seconds)

    import uvicorn

    uvicorn.run(app, host=config.host, port=config.port,
                log_level=config.gateway_log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
