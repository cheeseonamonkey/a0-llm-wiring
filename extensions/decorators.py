"""Class-first provider authoring for a0_llm_wiring.

A provider is ONE Python file with ONE class: the provider's values as
plain class attributes and its behaviours as methods labelled with the
decorators in this module. Subclassing :class:`Provider` registers
everything with the wiring at import time -- provider-name filtering,
hook ordering, result plumbing and the fail-closed lifecycle semantics
are handled here, once, for every surface.

    # from plugins.cheeseonamonkey.a0_llm_wiring.extensions.decorators import (
    #     Provider, catalog, preflight)

    class Example(Provider):
        name = "example"
        title = "Example"
        url = "https://api.example.com/v1"
        key = "$EXAMPLE_API_KEY"
        api = "openai-responses"

        @catalog
        async def models(self) -> list[ModelRow]:
            return [{"id": "example/model-a", "contextWindow": 128000}]

        @preflight
        async def check(self, model: str, row: ModelRow) -> None:
            ...  # raise to block the call

The author never touches ``@after``, target strings, order numbers or
``call.args`` / ``call.result``: those remain the underlying contract
this adapter maps onto (see ``TARGETS``), and raw string-target hooks
keep working alongside.

Why a class at all: the A0Lite loader imports each plugin's extension
modules and dispatches hooks from global registries keyed by target
string, so registration is a side effect of import. Class definition is
the import-time moment a provider file controls, so
``Provider.__init_subclass__`` performs the registration there. No
loader support for class discovery is needed or used.

Surfaces: ``api`` names one of the wiring's three native transports --
``"openai-responses"`` (the newer OpenAI API), ``"openai-chat"`` (Chat
Completions, the compatibility surface most OpenAI-compatible providers
speak) or ``"anthropic-messages"`` -- or a custom name when the class
overrides the transport itself with :func:`transport` (the Cohere
shape: native protocol, own transport, same lifecycle labels).
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, ClassVar, Optional

from core.extensions import after
from extensions import llm

from ._util import maybe_await as _maybe_await
from .rows import ModelRow, normalize_catalog as _normalize_catalog

__all__ = [
    "Provider", "ModelRow", "TARGETS", "HOOK_ORDER",
    "catalog", "preflight", "selection", "context_window",
    "system", "transport",
    "responses_input", "responses_payload",
    "chat_input", "chat_payload",
    "messages_input", "messages_payload", "messages_sanitize",
]

_PROVIDERS = "plugins.cheeseonamonkey.a0_llm_wiring.extensions.providers"
_WIRING = "plugins.cheeseonamonkey.a0_llm_wiring.extensions.wiring"

#: Every labelled mapping point, role -> underlying hook target string.
#: The string targets are the stable contract; these names are the
#: authoring surface over them.
TARGETS = {
    "presets": f"{_PROVIDERS}.presets",
    "catalog": f"{_PROVIDERS}.catalog",
    "validate_selection": f"{_PROVIDERS}.validate_selection",
    "preflight": f"{_PROVIDERS}.preflight",
    "context_window": f"{_PROVIDERS}.context_window",
    "responses_input": f"{_WIRING}.responses_input",
    "responses_payload": f"{_WIRING}.responses_payload",
    "chat_input": f"{_WIRING}.chat_input",
    "chat_payload": f"{_WIRING}.chat_payload",
    "messages_input": f"{_WIRING}.messages_input",
    "messages_payload": f"{_WIRING}.messages_payload",
    "messages_sanitize": f"{_WIRING}.messages_sanitize",
}

#: The one hook order the adapter registers at. Authors never pick one.
HOOK_ORDER = 500

#: Transport names the wiring itself implements. A class may point its
#: ``api`` attribute at one of these, but may not override them with
#: :func:`transport` -- shape those through the stage decorators.
BUILTIN_APIS = ("chat", "openai-responses", "openai-chat", "anthropic-messages")


# -- method markers ------------------------------------------------------
# A marker only tags the function with its role; Provider.__init_subclass__
# performs the actual registration. That keeps one registration path for
# every role (the shared abstraction the surfaces compose).

def _tag(role: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn.__a0_llm_wiring_role__ = role  # type: ignore[attr-defined]
        return fn
    return decorate


def catalog(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label the method that returns this provider's verified catalog.

    Maps to the ``providers.catalog`` target. The method takes ``self``
    (and optionally the host ``provider`` object) and returns
    ``list[ModelRow]`` (wrapped into the verified
    catalog dict, ``selectable`` defaulting to ``True``) or a full
    catalog dict, which passes through unchanged. Sync or async.
    ``catalog(self, provider)`` is supported for providers that need the
    configured provider record (url/key) during discovery.

    Example::

        @catalog
        async def models(self) -> list[ModelRow]:
            return [{"id": "example/model-a", "contextWindow": 128000}]
    """
    return _tag("catalog")(fn)


def preflight(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label the method the wiring calls before a model is used.

    Maps to the ``providers.preflight`` target. Signature:
    ``(model: str, row: ModelRow) -> None``. Raise to block the call;
    the wiring's fail-closed semantics do the rest. Sync or async.
    """
    return _tag("preflight")(fn)


def selection(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label the method that decides whether a selection is acceptable.

    Maps to the ``providers.validate_selection`` target. Signature:
    ``(model: str, row: ModelRow) -> bool`` or
    ``(model: str, row: ModelRow, rows: dict[str, ModelRow]) -> bool``.
    Return ``None`` to keep the wiring's default verdict for the row.
    """
    return _tag("selection")(fn)


def context_window(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label the method that reports a model's context window.

    Maps to the ``providers.context_window`` target. Signature:
    ``(model: str, row: ModelRow) -> int | None`` returning the context
    window in tokens; ``None`` keeps the wiring's row-derived value.
    """
    return _tag("context_window")(fn)


def system(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label the method that shapes the Anthropic session system prompt.

    Anthropic carries the system prompt as a top-level Messages
    parameter, separate from the message list, for the whole session.
    This is the labelled mapping point for it: it maps onto the
    ``messages_input`` target, receiving ``(system, messages)`` and
    returning the replacement system prompt, or ``None`` to keep it.
    It applies to every ``anthropic-messages`` call in the session --
    that is what session-wide means on this API.
    """
    return _tag("system")(fn)


def transport(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label the method that IS this provider's transport (override).

    The escape hatch for providers that fit neither OpenAI nor Anthropic
    shapes (Cohere is the family's example: a native protocol with its
    own wire format). The class keeps the lifecycle labels
    (``@catalog`` / ``@preflight`` / ...) and overrides only the
    transport: signature ``(provider, model, messages, on_text, tools)``
    with the host's APIS entry shape, registered under the class's
    ``api`` attribute. ``api`` must be a custom name -- the wiring's own
    surfaces are shaped through the stage decorators, not replaced.
    """
    return _tag("transport")(fn)


def responses_input(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label a Responses input-shaping method.

    Maps to the ``responses_input`` target. Signature:
    ``(instructions, items) -> tuple | None``; return the replacement
    ``(instructions, items)`` or ``None`` to keep the converted input.
    """
    return _tag("responses_input")(fn)


def responses_payload(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label a Responses payload-shaping method.

    Maps to the ``responses_payload`` target. Signature:
    ``(provider, model, payload) -> dict | None``.
    """
    return _tag("responses_payload")(fn)


def chat_input(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label a Chat Completions input-shaping method.

    Maps to the ``chat_input`` target. Signature:
    ``(messages) -> list | None`` over the converted wire messages.
    """
    return _tag("chat_input")(fn)


def chat_payload(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label a Chat Completions payload-shaping method.

    Maps to the ``chat_payload`` target. Signature:
    ``(provider, model, payload) -> dict | None``.
    """
    return _tag("chat_payload")(fn)


def messages_input(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label an Anthropic input-shaping method.

    Maps to the ``messages_input`` target. Signature:
    ``(system, messages) -> tuple | None``. For shaping only the
    session-wide system prompt, prefer :func:`system`.
    """
    return _tag("messages_input")(fn)


def messages_payload(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label an Anthropic payload-shaping method.

    Maps to the ``messages_payload`` target. Signature:
    ``(provider, model, system, payload) -> dict | None``; ``system`` is
    the session-wide system prompt as its own argument, exactly as the
    Messages API carries it.
    """
    return _tag("messages_payload")(fn)


def messages_sanitize(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Label an Anthropic payload-sanitizing method.

    Maps to the ``messages_sanitize`` target (the Tinker-shape cleanup
    step). Signature: ``(payload) -> dict | None``.
    """
    return _tag("messages_sanitize")(fn)


# -- shared registration machinery ---------------------------------------
# One path for every role: filter by provider name, await if needed,
# replace the result only when the method returns a value. The surfaces
# differ only in the argument/result shapes, handled per role below.

_REGISTERED: dict[str, type] = {}


def _stage_hook(role: str, bound: Callable[..., Any]) -> Callable[..., Any]:
    """Build the @after hook for one stage role.

    Stage methods receive the stage's *result* (plus leading identity
    arguments where the author needs them) and return a replacement or
    ``None``. That single convention is the whole stage plumbing.
    """
    def hook(call: Any) -> None:
        result = call.result
        if role in ("responses_input", "messages_input"):
            if not (isinstance(result, tuple) and len(result) == 2):
                return
            replacement = bound(result[0], result[1])
        elif role == "system":
            if not (isinstance(result, tuple) and len(result) == 2):
                return
            replacement_system = bound(result[0], result[1])
            if replacement_system is not None:
                call.result = (replacement_system, result[1])
            return
        elif role in ("responses_payload", "chat_payload"):
            provider, model = call.args[0], call.args[1]
            replacement = bound(provider, model, result)
        elif role == "messages_payload":
            provider, model, system_prompt = call.args[0], call.args[1], call.args[2]
            replacement = bound(provider, model, system_prompt, result)
        elif role in ("chat_input", "messages_sanitize"):
            replacement = bound(result)
        else:  # pragma: no cover - roles are a closed set
            return
        if inspect.isawaitable(replacement):
            raise TypeError(f"{role} stage methods must be synchronous")
        if replacement is not None:
            call.result = replacement
    return hook


_STAGE_TARGETS = {
    "responses_input": TARGETS["responses_input"],
    "responses_payload": TARGETS["responses_payload"],
    "chat_input": TARGETS["chat_input"],
    "chat_payload": TARGETS["chat_payload"],
    "messages_input": TARGETS["messages_input"],
    "messages_payload": TARGETS["messages_payload"],
    "messages_sanitize": TARGETS["messages_sanitize"],
    "system": TARGETS["messages_input"],
}


class Provider:
    """Base class for one-file providers. See the module docstring.

    Class attributes (all optional except ``name``):

    - ``name``: the provider's config name, e.g. ``"example"``.
    - ``title`` / ``description``: preset display values.
    - ``url``: the provider's API base URL (may carry a path suffix).
    - ``key``: the credential reference, e.g. ``"$EXAMPLE_API_KEY"``.
    - ``api``: one of the wiring's surfaces (``"openai-responses"``,
      ``"openai-chat"``, ``"anthropic-messages"``) or a custom transport
      name paired with a :func:`transport` method.
    - ``body`` / ``headers``: extra request fields/headers for the host's
      ``Provider`` record; the transports read ``provider.body["openai"]``
      / ``provider.body["anthropic"]`` and ``provider.headers``. User
      values always win over class defaults.

    Attributes that are set become the provider's preset defaults;
    user-configured values always win over them.
    """

    name: ClassVar[str] = ""
    title: ClassVar[Optional[str]] = None
    description: ClassVar[Optional[str]] = None
    url: ClassVar[Optional[str]] = None
    key: ClassVar[Optional[str]] = None
    api: ClassVar[Optional[str]] = None
    body: ClassVar[Optional[dict]] = None
    headers: ClassVar[Optional[dict]] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _register_provider(cls)


def _register_provider(cls: type) -> None:
    name = getattr(cls, "name", "")
    if not isinstance(name, str) or not name:
        raise ValueError("provider class must set a non-empty `name` attribute")
    if name in _REGISTERED:
        raise ValueError(f"duplicate provider name registered: {name}")
    _REGISTERED[name] = cls
    instance = cls()

    methods: dict[str, Callable[..., Any]] = {}
    for attr_name, member in vars(cls).items():
        role = getattr(member, "__a0_llm_wiring_role__", None)
        if role:
            methods[role] = getattr(instance, attr_name)

    # Preset defaults from the class values. The presets target takes
    # the whole settings dict: this provider's entry is defaults merged
    # under the user's entry (user values win, blanks filled).
    defaults = {field: getattr(cls, field)
                for field in ("title", "description", "url", "key", "api", "body", "headers")
                if getattr(cls, field, None) is not None}
    if defaults:
        def preset_hook(call: Any, _name: str = name,
                        _defaults: dict = defaults) -> None:
            if call.exception is not None or not isinstance(call.result, dict):
                return
            providers = call.result.get("providers")
            if not isinstance(providers, dict):
                return
            current = providers.get(_name)
            merged = dict(_defaults)
            if isinstance(current, dict):
                for key, value in current.items():
                    if value in (None, ""):
                        continue
                    if isinstance(value, dict) and isinstance(merged.get(key), dict):
                        merged[key] = {**merged[key], **value}
                    else:
                        merged[key] = value
            providers[_name] = merged
        after(TARGETS["presets"], order=HOOK_ORDER)(preset_hook)

    if "catalog" in methods:
        bound = methods["catalog"]
        try:
            _catalog_params = list(inspect.signature(bound).parameters)
        except (TypeError, ValueError):
            _catalog_params = []
        _catalog_wants_provider = bool(_catalog_params)

        async def catalog_hook(call: Any, _name: str = name,
                               _bound: Callable[..., Any] = bound,
                               _wants_provider: bool = _catalog_wants_provider) -> None:
            provider = call.args[0] if call.args else None
            if getattr(provider, "name", None) != _name:
                return
            if _wants_provider:
                call.result = _normalize_catalog(await _maybe_await(_bound(provider)))
            else:
                call.result = _normalize_catalog(await _maybe_await(_bound()))
        after(TARGETS["catalog"], order=HOOK_ORDER)(catalog_hook)

    if "preflight" in methods:
        bound = methods["preflight"]

        async def preflight_hook(call: Any, _name: str = name,
                                 _bound: Callable[..., Any] = bound) -> None:
            provider = call.args[0] if call.args else None
            if getattr(provider, "name", None) != _name:
                return
            await _maybe_await(_bound(call.args[1], call.args[2]))
        after(TARGETS["preflight"], order=HOOK_ORDER)(preflight_hook)

    if "selection" in methods:
        bound = methods["selection"]
        try:
            _selection_params = list(inspect.signature(bound).parameters)
        except (TypeError, ValueError):
            _selection_params = []
        _selection_wants_rows = len(_selection_params) >= 3

        async def selection_hook(call: Any, _name: str = name,
                                 _bound: Callable[..., Any] = bound,
                                 _wants_rows: bool = _selection_wants_rows) -> None:
            provider = call.args[0] if call.args else None
            if getattr(provider, "name", None) != _name:
                return
            model = call.args[1] if len(call.args) > 1 else None
            rows = call.args[2] if len(call.args) > 2 else None
            row = rows.get(model) if isinstance(rows, dict) and model is not None else None
            if _wants_rows:
                verdict = await _maybe_await(_bound(model, row, rows))
            else:
                verdict = await _maybe_await(_bound(model, row))
            if verdict is not None:
                call.result = bool(verdict)
        after(TARGETS["validate_selection"], order=HOOK_ORDER)(selection_hook)

    if "context_window" in methods:
        bound = methods["context_window"]

        async def context_hook(call: Any, _name: str = name,
                               _bound: Callable[..., Any] = bound) -> None:
            provider = call.args[0] if call.args else None
            if getattr(provider, "name", None) != _name:
                return
            limits = await _maybe_await(_bound(call.args[1], call.args[2]))
            if isinstance(limits, int) and not isinstance(limits, bool) and limits > 0:
                call.result = limits
        after(TARGETS["context_window"], order=HOOK_ORDER)(context_hook)

    for role, target in _STAGE_TARGETS.items():
        if role in methods:
            after(target, order=HOOK_ORDER)(_stage_hook(role, methods[role]))

    if "transport" in methods:
        api = getattr(cls, "api", None)
        if not api:
            raise ValueError(
                f"{name}: a @transport override requires the `api` class attribute")
        if api in BUILTIN_APIS:
            raise ValueError(
                f"{name}: @transport cannot replace the wiring surface {api!r}; "
                "shape it with the stage decorators instead")
        llm.APIS[api] = methods["transport"]
