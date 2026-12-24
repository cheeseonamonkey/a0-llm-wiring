"""Thinking Machines (Tinker Serving) catalog core.

Thinking Machines publishes its Serving roster as one machine-readable
document (the serverless model table in the Tinker docs): each row
carries the serving model ID (``tinker_id``), its context length and
its per-million-token prices. Roster, pricing and metadata are
therefore a single verified source - there are no enrichers and no
second authority to join, which is why this core is smaller than its
siblings'. The serving API itself has no catalog route on the
Anthropic-compatible base (no /v1/models), so the published document
is the roster of record.

Model strings follow the Tinker Serving grammar: a serving model ID
alone serves the base model; '<serving ID>;<tinker://.../sampler_
weights/<checkpoint>>' serves one of the account's trained
checkpoints on that base. Checkpoints are account-owned, so the
catalog verifies the base; the checkpoint part is shape-checked only.

Standard library only; no import-time network, disk writes or secret
resolution.
"""
import asyncio
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_REQUIRED_PRICE = ("input", "output")
_OPTIONAL_PRICE = ("cacheRead", "cacheWrite")


def _valid_id(value):
    return isinstance(value, str) and bool(value) and value == value.strip() and not any(ord(c) < 32 or ord(c) == 127 for c in value)


def _number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return value > 0 if positive else value >= 0


def _money(value):
    """Parse a per-million-token price: number or '$0.30' string."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value >= 0 else None
    if isinstance(value, str):
        text = value.strip().lstrip("$").replace(",", "")
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) and number >= 0 else None
    return None


def _context_window(value):
    """Parse a context length: 262144, '262144' or '256K' / '1M'."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        text = value.strip().upper()
        factor = 1
        if text.endswith("K"):
            factor, text = 1024, text[:-1]
        elif text.endswith("M"):
            factor, text = 1024 * 1024, text[:-1]
        try:
            number = int(text)
        except ValueError:
            return None
        return number * factor if number > 0 else None
    return None


def parse_model_id(value):
    """Split a Thinking Machines model string into base + checkpoint.

    Grammar (Tinker Serving docs): '<serving model ID>' alone, or
    '<serving model ID>;<tinker://.../sampler_weights/<checkpoint>>'
    for a trained checkpoint. Returns None for anything else.
    """
    if not isinstance(value, str) or not value or value != value.strip():
        return None
    base, sep, checkpoint = value.partition(";")
    if not _valid_id(base):
        return None
    if not sep:
        return {"base": base, "checkpoint": None}
    if not checkpoint.startswith("tinker://") or "/sampler_weights/" not in checkpoint:
        return None
    tail = checkpoint.split("/sampler_weights/", 1)[1]
    if not tail or ";" in checkpoint:
        return None
    return {"base": base, "checkpoint": checkpoint}


def build_catalog(data):
    """Build the catalog from the published Serving roster document.

    One document carries roster, prices and context together, so a row
    is selectable exactly when its ID is well-formed, its input/output
    prices parse, and its context length parses. Capabilities the
    roster does not state (tools, vision, reasoning) stay unknown.
    """
    if not isinstance(data, dict):
        raise ValueError("catalog input must be an object")
    roster = data.get("roster")
    if not isinstance(roster, list):
        raise ValueError("invalid model roster")
    by_id = {}
    for row in roster:
        if not isinstance(row, dict) or not _valid_id(row.get("tinker_id")):
            raise ValueError("invalid model id")
        ident = row["tinker_id"]
        clean = deepcopy(row)
        if ident in by_id and by_id[ident] != clean:
            raise ValueError("conflicting duplicate model")
        by_id[ident] = clean
    models = []
    for ident in sorted(by_id):
        row = by_id[ident]
        price_in, price_out = _money(row.get("input")), _money(row.get("output"))
        pricing = None
        if price_in is not None and price_out is not None:
            pricing = {"input": price_in, "output": price_out,
                       "cacheRead": _money(row.get("cached_input")),
                       "cacheWrite": None,
                       "currency": "USD", "unit": "million-tokens"}
        context = _context_window(row.get("context"))
        models.append({
            "id": ident,
            "selectable": pricing is not None and context is not None,
            "pricing": pricing, "contextWindow": context, "maxOutput": None,
            "tools": None, "vision": None, "reasoning": None,
            "description": None, "benchmarks": None, "provenance": {},
            "priceStatus": "verified" if pricing is not None else "unknown",
        })
    return {"models": models, "availability": "verified"}


def reconcile(data, provider=None):
    reference = data.get("reference") or {}
    current = data.get("current") or {}
    previous = data.get("previous") or {}
    notices = []
    expected = provider or os.environ.get("A0LITE_PROVIDER", "thinkingmachines")
    if reference.get("provider") != expected:
        return {"action": "ignore", "notices": []}
    parsed = parse_model_id(reference.get("id"))
    if parsed is None:
        return {"action": "block", "reason": "unverified", "notices": []}
    model = next((m for m in current.get("models", []) if m.get("id") == parsed["base"]), None)
    if model is None:
        return {"action": "block", "reason": "removed" if current.get("availability") == "verified" else "unverified", "notices": []}
    if current.get("availability") != "verified" or not model.get("selectable"):
        return {"action": "block", "reason": "unavailable", "notices": []}
    old_price = previous.get("pricing") if isinstance(previous, dict) else None
    new_price = model.get("pricing")
    if old_price is not None and new_price is not None:
        old_values = [old_price.get(k) for k in (*_REQUIRED_PRICE, *_OPTIONAL_PRICE)]
        new_values = [new_price.get(k) for k in (*_REQUIRED_PRICE, *_OPTIONAL_PRICE)]
        old_values = [0 if x is None else x for x in old_values]
        new_values = [0 if x is None else x for x in new_values]
        if all(x == 0 for x in old_values) and any(x > 0 for x in new_values):
            return {"action": "confirm", "model": model, "reason": "free-to-paid", "notices": []}
        if any(n is not None and o is not None and n > o for o, n in zip(old_values, new_values)):
            notices.append("price-increased")
    if previous.get("contextWindow") and model.get("contextWindow") and model["contextWindow"] < previous["contextWindow"]:
        notices.append("context-shrunk")
    return {"action": "use", "model": model, "notices": notices}


# ---------------------------------------------------------------------------
# HTTP sources: one async callable per catalog source.
#
# The credential travels only to provider-owned endpoints (roster, pricing,
# provider metadata). Public enrichers (OpenRouter, Models.dev) never see
# it. Redirects are refused, bodies are size-bounded, and error text never
# contains the credential.
# ---------------------------------------------------------------------------

_MAX_BODY = 8 * 1024 * 1024
_AUTHED_SOURCES = frozenset()  # no source is authenticated


def _redact(text, secret):
    return text.replace(secret, "***") if secret else text


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises HTTPError for the 3xx itself


def _get_json(url, credential, timeout):
    headers = {"Accept": "application/json", "User-Agent": "a0lite-provider"}
    if credential:
        headers["Authorization"] = "Bearer " + credential
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(_MAX_BODY + 1)
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read(500).decode("utf-8", "replace").strip()
        except Exception:
            pass
        message = f"HTTP {error.code} for {url}" + (f": {detail}" if detail else "")
        raise RuntimeError(_redact(message, credential)) from None
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(_redact(f"request failed for {url}: {error}", credential)) from None
    if len(body) > _MAX_BODY:
        raise ValueError(f"response from {url} exceeds {_MAX_BODY} bytes")
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError(f"invalid JSON from {url}") from None


def _normalize_source(name, data):
    if name == "roster":
        if not isinstance(data, list):
            raise ValueError("invalid model roster")
        return data
    raise ValueError(f"unknown catalog source {name}")


def create_http_sources(urls, credential=None, timeout=5.0):
    """Map each catalog source name to an async callable returning its data.

    No source is authenticated: the roster is a public document, and
    the provider credential is only ever sent to the serving base
    itself (by the transport), never to a catalog host.
    """
    sources = {}
    for name, url in urls.items():
        async def fetch(name=name, url=url):
            data = await asyncio.to_thread(_get_json, url, None, timeout)
            return _normalize_source(name, data)

        sources[name] = fetch
    return sources


# ---------------------------------------------------------------------------
# The catalog is the machine-readable Serving table Thinking Machines
# publishes in its documentation (verified live 2026-12-20): the
# Anthropic-compatible serving base has no /v1/models route, so this
# document is the roster of record for every instance. A catalogFixture
# 'roster' entry overrides it (the offline suites inject a loopback
# fixture that way).
# ---------------------------------------------------------------------------

_PRODUCTION_ROSTER_URL = "https://tinker-docs.thinkingmachines.ai/tinker/serverless.json"


def catalog_urls(provider, provider_url, fixture=None):
    """Resolve the catalog source URLs for one provider instance."""
    if fixture and fixture.get("roster"):
        return {"roster": fixture["roster"]}
    return {"roster": _PRODUCTION_ROSTER_URL}


# ---------------------------------------------------------------------------
# Metadata cache: one JSON file per source, written atomically, newest
# fetchedAt wins. Public metadata only; credential-shaped content and
# path-escaping source names are rejected before anything touches disk.
# ---------------------------------------------------------------------------

_SECRET_KEYS = frozenset({
    "credential", "credentials", "secret", "token", "apikey", "api_key",
    "password", "authorization",
})
_SOURCE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _reject_secrets(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.lower().replace("-", "_") in _SECRET_KEYS:
                raise ValueError("cache entries must not contain credentials")
            _reject_secrets(item)
    elif isinstance(value, list):
        for item in value:
            _reject_secrets(item)


def _validate_entry(entry):
    if not isinstance(entry, dict):
        raise ValueError("cache entry must be an object")
    if entry.get("schemaVersion") != 1:
        raise ValueError("unsupported cache schema version")
    if not isinstance(entry.get("rows"), list):
        raise ValueError("cache entry rows must be a list")
    fetched = entry.get("fetchedAt")
    if fetched is not None and not _number(fetched):
        raise ValueError("cache entry fetchedAt must be a number")
    _reject_secrets(entry)
    return entry


@contextmanager
def _cache_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory / ".cache.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class _Cache:
    def __init__(self, directory, clock):
        self._directory = Path(directory)
        self._clock = clock
        self._lock = threading.Lock()

    def _path(self, name):
        if not isinstance(name, str) or not _SOURCE_NAME.match(name):
            raise ValueError(f"invalid cache source name: {name!r}")
        return self._directory / (name + ".json")

    def read(self, name):
        try:
            return _validate_entry(json.loads(self._path(name).read_text("utf-8")))
        except (OSError, ValueError):
            return None

    def write(self, name, entry):
        path = self._path(name)
        entry = _validate_entry(deepcopy(entry))
        if entry.get("fetchedAt") is None:
            entry["fetchedAt"] = self._clock()
        with self._lock, _cache_lock(self._directory):
            current = self.read(name)
            if current is not None and (current.get("fetchedAt") or 0) > entry["fetchedAt"]:
                return  # a newer entry is already stored; never go backwards
            fd, tmp = tempfile.mkstemp(dir=self._directory, prefix=".write-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(entry, handle)
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise


def create_cache(directory, clock=None):
    """A per-source metadata cache rooted at directory."""
    return _Cache(directory, clock or (lambda: int(time.time() * 1000)))


# ---------------------------------------------------------------------------
# Discovery: demand-driven, coalesced refresh of every catalog source.
# Required sources (roster, pricing, provider metadata) decide the catalog;
# optional enrichers join only when they answer promptly and can never add
# models. A failed roster degrades the last verified catalog to unverified
# instead of emptying it; a failed price source revokes prices only.
# ---------------------------------------------------------------------------

_REQUIRED_SOURCES = ("roster",)
_OPTIONAL_SOURCES = ()
_OPTIONAL_GRACE = 0.25  # seconds an optional source may lag a refresh
_FAILED = object()


class _Discovery:
    def __init__(self, sources, timeout=5.0, cache=None, clock=None):
        self._sources = dict(sources)
        self._timeout = timeout
        self._cache = cache
        self._clock = clock or (lambda: int(time.time() * 1000))
        self._snapshot = {"models": [], "availability": "unverified"}
        self._generation = 0
        self._inflight = None
        self._closed = False

    def snapshot(self):
        return deepcopy(self._snapshot)

    async def refresh(self):
        if self._closed:
            return self.snapshot()
        task = self._inflight
        if task is None or task.done():
            task = self._inflight = asyncio.ensure_future(self._run())
        return await asyncio.shield(task)

    async def close(self):
        self._closed = True

    async def _run(self):
        self._generation += 1
        generation = self._generation
        tasks = {name: asyncio.ensure_future(self._call(fetch))
                 for name, fetch in self._sources.items()}
        try:
            catalog = await self._assemble(tasks)
        finally:
            for task in tasks.values():
                if not task.done():
                    task.cancel()
        if not self._closed and generation == self._generation:
            self._snapshot = catalog
        return catalog

    @staticmethod
    async def _call(fetch):
        return await fetch()

    async def _take(self, task):
        try:
            return await asyncio.wait_for(asyncio.shield(task), self._timeout)
        except Exception:
            return _FAILED

    async def _assemble(self, tasks):
        required = {}
        for name in _REQUIRED_SOURCES:
            if name in tasks:
                required[name] = await self._take(tasks[name])
        optional = {}
        pending = [name for name in _OPTIONAL_SOURCES if name in tasks]
        if pending:
            done, _ = await asyncio.wait([tasks[name] for name in pending],
                                         timeout=_OPTIONAL_GRACE)
            for name in pending:
                task = tasks[name]
                if task in done and task.exception() is None:
                    optional[name] = task.result()
                    self._store(name, optional[name])
        if required.get("roster", _FAILED) is _FAILED:
            return self._degraded()
        try:
            return build_catalog({"roster": required["roster"]})
        except ValueError:
            return self._degraded()

    @staticmethod
    def _or_empty(value):
        return [] if value is _FAILED else value

    def _degraded(self):
        models = []
        for model in self._snapshot.get("models", []):
            model = deepcopy(model)
            model["selectable"] = False
            models.append(model)
        return {"models": models, "availability": "unverified"}

    def _store(self, name, rows):
        if self._cache is None:
            return
        try:
            self._cache.write(name.lower(), {
                "schemaVersion": 1, "fetchedAt": self._clock(),
                "etag": None, "rows": rows,
            })
        except Exception:
            pass  # the cache is an optimization; never fail discovery over it


def create_discovery(sources, timeout=5.0, cache=None, clock=None):
    """A coalesced, generation-guarded catalog refresher over sources."""
    return _Discovery(sources, timeout=timeout, cache=cache, clock=clock)


def catalog_rows(rows):
    """Rows in a0_llm_wiring's catalog shape.

    The core's canonical rows carry the capability flags (tools, vision,
    reasoning) as top-level booleans; the wiring's catalog contract
    reserves the top-level `reasoning`/`thinking` fields for effort/mode
    lists, so the flags move under `capabilities` at this boundary.
    """
    out = []
    for row in rows:
        row = dict(row)
        caps = dict(row.get("capabilities") or {})
        for key in ("tools", "vision", "reasoning"):
            value = row.pop(key, None)
            if value is not None:
                caps.setdefault(key, value)
        if caps:
            row["capabilities"] = caps
        out.append(row)
    return out
