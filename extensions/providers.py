"""Provider lifecycle hooks for A0Lite LLM wiring.

Public dependency surface for provider plugins. Extend these named targets with
A0Lite decorators; do not import this module from provider plugins.

Hook targets (stable):
  plugins.cheeseonamonkey.a0_llm_wiring.extensions.providers.presets
  plugins.cheeseonamonkey.a0_llm_wiring.extensions.providers.catalog
  plugins.cheeseonamonkey.a0_llm_wiring.extensions.providers.validate_selection
  plugins.cheeseonamonkey.a0_llm_wiring.extensions.providers.preflight
  plugins.cheeseonamonkey.a0_llm_wiring.extensions.providers.context_window

Design:
- one-file provider plugins
- fail closed for catalog/selection/preflight
- no startup network
- no mutation of user config values
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any

from ._util import is_int as _is_int, maybe_await as _maybe_await
from .rows import validate_catalog as _rows_from_catalog
from core import config
from core.extensions import after, before, extensible
from extensions import llm

_STATE_KEY = "_a0lite_a0_llm_wiring_provider_state"


def _state() -> dict[str, Any]:
    state = globals().get(_STATE_KEY)
    if not isinstance(state, dict):
        state = {"installed": False, "snapshots": {}, "refreshes": {}, "lock": Lock()}
        globals()[_STATE_KEY] = state
    return state


def _provider_name(provider: Any) -> str:
    return str(getattr(provider, "name", "") or "")


def _provider_settings(provider: Any, settings: dict | None = None) -> dict:
    cfg = settings if isinstance(settings, dict) else (config.load() if hasattr(config, "load") else {})
    providers = cfg.get("providers", {}) if isinstance(cfg, dict) else {}
    name = _provider_name(provider)
    raw = providers.get(name, {}) if isinstance(providers, Mapping) else {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def _snapshot_key(provider: Any, settings: dict | None = None) -> tuple[str, str, str]:
    cfg = _provider_settings(provider, settings)
    return (_provider_name(provider), str(cfg.get("url", "")), str(cfg.get("key", "")))


def _looks_like_catalog(value: Any) -> bool:
    return isinstance(value, Mapping) and ("availability" in value or "models" in value)


def _selectable_ids(rows: Mapping[str, dict]) -> list[str]:
    return [model_id for model_id, row in rows.items() if isinstance(row, Mapping) and row.get("selectable") is True]


def _run_sync(coro):
    """Run async validation from sync host hooks.

    When a loop is already running, execute in a worker thread and block the
    caller until it finishes. Loop-bound provider objects may not be usable
    from the worker's separate event loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    def runner():
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="a0lite-wiring") as ex:
        return ex.submit(runner).result()


async def _resolve_catalog(provider: Any, settings: dict | None = None) -> dict[str, dict] | None:
    """Return validated rows for participating provider, else None.

    A provider participates when its catalog hook returns a catalog-shaped value.
    Returning None means "not participating".
    """
    cfg = _provider_settings(provider, settings)
    key = _snapshot_key(provider, settings)
    state = _state()
    token = object()
    with state["lock"]:
        state["refreshes"][key] = token
    try:
        result = await _maybe_await(catalog(provider, cfg))
        if result is not None:
            if not _looks_like_catalog(result):
                raise TypeError("catalog hook must return catalog object or None")
            rows = _rows_from_catalog(result)
    except BaseException:
        with state["lock"]:
            if state["refreshes"].get(key) is token:
                state["snapshots"].pop(key, None)
                state["refreshes"].pop(key, None)
        raise
    with state["lock"]:
        if state["refreshes"].get(key) is token:
            if result is None:
                state["snapshots"].pop(key, None)
            else:
                state["snapshots"][key] = rows
            state["refreshes"].pop(key, None)
    return rows if result is not None else None


def _current_provider(provider_name: str | None):
    if not provider_name:
        return None
    providers = llm.providers() if hasattr(llm, "providers") else {}
    if isinstance(providers, Mapping):
        return providers.get(provider_name)
    return None


# ---- public extensible targets ------------------------------------------------

@extensible
def presets(settings: dict) -> dict:
    """Provider preset extension point. Return settings mapping."""
    return settings


@extensible
async def catalog(provider: Any, settings: dict) -> dict | None:
    """Provider catalog extension point.

    Return verified catalog object or None (not participating).
    Async so provider hooks may perform I/O.
    """
    return None


@extensible
async def validate_selection(provider: Any, model: str, rows: dict[str, dict]) -> bool:
    """Selection policy extension point. Return True if model may be selected."""
    row = rows.get(model)
    return bool(isinstance(row, Mapping) and row.get("selectable") is True)


@extensible
async def preflight(provider: Any, model: str, row: dict | None) -> None:
    """Inference preflight extension point. Raise to block request."""
    return None


@extensible
def context_window(provider: Any, model: str, row: dict | None) -> int | None:
    """Return the verified context window (tokens) for a model, or None.

    Metadata accessor: the wiring never adjusts the host's compaction or
    context limits. Hosts/consumers may use this value as they see fit.
    """
    if isinstance(row, Mapping):
        value = row.get("contextWindow")
        if _is_int(value) and value > 0:
            return value
    return None


# ---- host integration ---------------------------------------------------------
def install() -> None:
    """Install lifecycle hooks once. No network, no background work."""
    st = _state()
    if st.get("installed"):
        return

    @after("core.config.load", order=500)
    def apply_presets(call):
        if call.exception is not None or not isinstance(call.result, dict):
            return
        result = presets(call.result)
        if isinstance(result, dict):
            call.result = result

    @before("extensions.llm.models", order=-1000)
    async def verified_models(call):
        provider = call.args[0] if call.args else call.kwargs.get("provider")
        if provider is None:
            return
        rows = await _resolve_catalog(provider)
        if rows is None:
            return
        call.result = _selectable_ids(rows)

    @before("extensions.llm.complete", order=-1000)
    async def verified_preflight(call):
        try:
            provider, model = llm.current()
        except Exception:
            return
        if provider is None or not isinstance(model, str) or not model:
            return
        rows = await _resolve_catalog(provider)
        if rows is None:
            return
        allowed = await _maybe_await(validate_selection(provider, model, rows))
        if allowed is not True:
            raise ValueError(f"{_provider_name(provider)}: model is not available: {model}")
        row = rows.get(model)
        await _maybe_await(preflight(provider, model, row))

    @before("core.config.save", order=-1000)
    def verified_save(call):
        values = call.args[0] if call.args else call.kwargs.get("values")
        if not isinstance(values, Mapping) or "model" not in values:
            return
        settings = config.load() if hasattr(config, "load") else {}
        provider_name = values.get("provider") or (settings.get("provider") if isinstance(settings, Mapping) else None)
        model = values.get("model")
        if not isinstance(provider_name, str) or not provider_name:
            return
        if not isinstance(model, str) or not model:
            return
        provider = _current_provider(provider_name)
        if provider is None:
            return

        async def check():
            rows = await _resolve_catalog(provider, settings if isinstance(settings, Mapping) else None)
            if rows is None:
                return
            allowed = await _maybe_await(validate_selection(provider, model, rows))
            if allowed is not True:
                raise ValueError(f"{provider_name}: model is not available: {model}")

        _run_sync(check())

    st["installed"] = True


# Install on import. Safe: registers hooks only, no network.
install()
