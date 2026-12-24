"""Provider catalog policy plus its HTTP, cache and discovery adapters.

Policy (build_catalog, reconcile) is pure. The adapters below are the only
I/O in the module: bounded HTTP sources, an atomic on-disk metadata cache,
and demand-driven discovery that publishes verified catalogs.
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
_METADATA = ("name", "contextWindow", "maxOutput", "tools", "vision", "reasoning", "description", "benchmarks")


def _valid_id(value):
    return isinstance(value, str) and bool(value) and value == value.strip() and not any(ord(c) < 32 or ord(c) == 127 for c in value)


def _number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return value > 0 if positive else value >= 0


def _index(rows, key="id"):
    result = {}
    for row in rows or ():
        if not isinstance(row, dict) or not _valid_id(row.get(key)):
            continue
        ident = row[key]
        if ident in result and result[ident] != row:
            result[ident] = None
        else:
            result[ident] = row
    return result


def build_catalog(data):
    """Join verified roster, authoritative prices and exact-ID metadata."""
    if not isinstance(data, dict):
        raise ValueError("catalog input must be an object")
    roster = data.get("roster")
    if not isinstance(roster, dict) or not isinstance(roster.get("data"), list) or roster.get("success") is False:
        raise ValueError("invalid model roster")
    raw = roster["data"]
    by_id = {}
    for row in raw:
        if not isinstance(row, dict) or not _valid_id(row.get("id")):
            raise ValueError("invalid model id")
        ident = row["id"]
        clean = deepcopy(row)
        if ident in by_id and by_id[ident] != clean:
            raise ValueError("conflicting duplicate model")
        by_id[ident] = clean
    prices = _index(data.get("pricing", []))
    sources = [
        _index(data.get("providerMetadata", [])),
        _index(data.get("openrouter", [])),
        _index(data.get("modelsDev", [])),
        _index(data.get("cached", [])),
    ]
    models = []
    for ident in sorted(by_id):
        price = prices.get(ident)
        pricing = None
        if price is not None and all(_number(price.get(k)) for k in _REQUIRED_PRICE):
            pricing = {k: price[k] for k in _REQUIRED_PRICE}
            for key in _OPTIONAL_PRICE:
                value = price.get(key)
                pricing[key] = value if _number(value) else None
        fields = {}
        for source in sources:
            row = source.get(ident)
            if row:
                for key in _METADATA:
                    if fields.get(key) is None and row.get(key) is not None:
                        fields[key] = deepcopy(row[key])
        context = fields.get("contextWindow")
        output = fields.get("maxOutput")
        limits_ok = (_number(context, positive=True) and _number(output, positive=True)
                     and context < 2**53 and output < 2**53 and output <= context)
        models.append({
            "id": ident, "selectable": pricing is not None and limits_ok, "pricing": pricing,
            "contextWindow": context, "maxOutput": output, "tools": fields.get("tools"),
            "vision": fields.get("vision"), "reasoning": fields.get("reasoning"),
            "description": fields.get("description"), "benchmarks": fields.get("benchmarks"),
            "provenance": {}, "priceStatus": "verified" if pricing is not None else "unknown",
        })
    return {"models": models, "availability": "verified"}


def reconcile(data, provider=None):
    reference = data.get("reference") or {}
    current = data.get("current") or {}
    previous = data.get("previous") or {}
    notices = []
    expected = provider or os.environ.get("A0LITE_PROVIDER", "crowllm")
    if reference.get("provider") != expected:
        return {"action": "ignore", "notices": []}
    model = next((m for m in current.get("models", []) if m.get("id") == reference.get("id")), None)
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
_AUTHED_SOURCES = frozenset({"roster", "pricing", "providerMetadata"})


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


def _openrouter_row(row):
    if not isinstance(row, dict) or not _valid_id(row.get("id")):
        return None
    arch = row.get("architecture") or {}
    top = row.get("top_provider") or {}
    params = row.get("supported_parameters") or []
    return {
        "id": row["id"],
        "name": row.get("name"),
        "contextWindow": row.get("context_length"),
        "maxOutput": top.get("max_completion_tokens"),
        "tools": "tools" in params,
        "vision": "image" in (arch.get("input_modalities") or []),
        "reasoning": any(p in params for p in ("reasoning", "include_reasoning")),
        "description": row.get("description"),
        "benchmarks": None,
    }


def _modelsdev_rows(data):
    rows = []
    for provider in data.values():
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        for model_id, model in models.items():
            if not isinstance(model, dict):
                continue
            limit = model.get("limit") or {}
            modalities = model.get("modalities") or {}
            rows.append({
                "id": model.get("id", model_id),
                "name": model.get("name"),
                "contextWindow": limit.get("context"),
                "maxOutput": limit.get("output"),
                "tools": model.get("tool_call"),
                "vision": "image" in (modalities.get("input") or []),
                "reasoning": model.get("reasoning"),
                "description": None,
                "benchmarks": None,
            })
    return rows


def _money(value):
    """Parse a Synthetic-style price: a number or a '$'-prefixed string.

    Returns the float value, or None when the value is not a usable
    non-negative finite price.
    """
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("$"):
            value = value[1:]
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _detailed_pricing(data):
    """Detailed-models payload (NanoGPT/Synthetic) -> canonical price rows.

    Both providers return one models document whose rows carry pricing.
    NanoGPT prices are USD per million tokens as numbers, with cache
    rates per thousand tokens in the same object; Synthetic prices are
    USD per token as '$'-prefixed strings. Canonical rows are USD per
    million tokens. Rows without usable mandatory prices are omitted,
    leaving those models' prices unknown.
    """
    rows = []
    for row in data.get("data") or ():
        if not isinstance(row, dict) or not _valid_id(row.get("id")):
            continue
        pricing = row.get("pricing")
        if not isinstance(pricing, dict):
            continue
        prompt, completion = pricing.get("prompt"), pricing.get("completion")
        if isinstance(prompt, str) or isinstance(completion, str):
            parsed = [_money(prompt), _money(completion),
                      _money(pricing.get("input_cache_reads")),
                      _money(pricing.get("input_cache_writes"))]
            if parsed[0] is None or parsed[1] is None:
                continue
            rows.append({"id": row["id"],
                         "input": parsed[0] * 1_000_000,
                         "output": parsed[1] * 1_000_000,
                         "cacheRead": None if parsed[2] is None else parsed[2] * 1_000_000,
                         "cacheWrite": None if parsed[3] is None else parsed[3] * 1_000_000,
                         "currency": "USD", "unit": "million-tokens"})
        else:
            if pricing.get("unit", "per_million_tokens") != "per_million_tokens":
                continue  # an unfamiliar unit is unknown, never guessed
            if not _number(prompt) or not _number(completion):
                continue
            cache_read = pricing.get("cacheReadInputPer1kTokens")
            cache_write = pricing.get("cacheWriteInputPer1kTokens")
            rows.append({"id": row["id"], "input": prompt, "output": completion,
                         "cacheRead": cache_read * 1000 if _number(cache_read) else None,
                         "cacheWrite": cache_write * 1000 if _number(cache_write) else None,
                         "currency": "USD", "unit": "million-tokens"})
    return rows


def _detailed_metadata(data):
    """Detailed-models payload (NanoGPT/Synthetic) -> metadata rows."""
    rows = []
    for row in data.get("data") or ():
        if not isinstance(row, dict) or not _valid_id(row.get("id")):
            continue
        capabilities = row.get("capabilities") or {}
        features = row.get("supported_features") or []
        modalities = (row.get("input_modalities")
                      or (row.get("architecture") or {}).get("input_modalities") or [])
        if "tool_calling" in capabilities:
            tools = capabilities["tool_calling"]
        elif features:
            tools = "tools" in features
        else:
            tools = None
        if "vision" in capabilities:
            vision = capabilities["vision"]
        elif modalities:
            vision = "image" in modalities
        else:
            vision = None
        if "reasoning" in capabilities:
            reasoning = capabilities["reasoning"]
        elif features:
            reasoning = "reasoning" in features
        else:
            reasoning = None
        rows.append({
            "id": row["id"],
            "name": row.get("display_name") or row.get("name"),
            "contextWindow": row.get("context_length"),
            "maxOutput": row.get("max_output_tokens", row.get("max_output_length")),
            "tools": tools, "vision": vision, "reasoning": reasoning,
            "description": row.get("description"), "benchmarks": None,
        })
    return rows


def _official_metadata(data):
    """CrowLLM official_pricing facts -> canonical metadata rows."""
    rows = []
    for ident, entry in (data.get("official_pricing") or {}).items():
        facts = (entry or {}).get("facts") or {}
        modalities = facts.get("input_modalities")
        rows.append({
            "id": ident, "name": ident,
            "contextWindow": facts.get("context"), "maxOutput": facts.get("output"),
            "tools": facts.get("tool_call"),
            "vision": ("image" in modalities) if isinstance(modalities, list) else None,
            "reasoning": facts.get("reasoning"),
            "description": None, "benchmarks": None,
        })
    return rows


def _newapi_envelope(data):
    return (isinstance(data, dict) and isinstance(data.get("data"), list)
            and any(isinstance(row, dict) and "model_ratio" in row
                    for row in data["data"]))


def _crowllm_pricing(raw, status):
    """NewAPI pricing + status -> canonical price rows.

    The conversion is pi-omp-crowllm's: input = model_ratio *
    (1_000_000 / quota_per_unit) * group_ratio, in USD per million
    tokens; output and cache rates multiply the input rate. Only
    token-priced rows whose applicable group ratios are uniform are
    representable; fixed-price and ambiguous rows stay unknown. An
    unverified quota scale (missing status, non-USD display) fails the
    source rather than guessing a conversion.
    """
    if not isinstance(raw, dict) or raw.get("success") is not True \
            or not isinstance(raw.get("data"), list):
        raise ValueError("invalid CrowLLM pricing")
    facts = status.get("data") if isinstance(status, dict) else None
    if not isinstance(status, dict) or status.get("success") is not True \
            or not isinstance(facts, dict) \
            or not _number(facts.get("quota_per_unit"), positive=True) \
            or facts.get("quota_display_type") != "USD":
        raise ValueError("unverified CrowLLM billing data")
    unit = 1_000_000 / facts["quota_per_unit"]
    groups = raw.get("group_ratio") or {}
    rows = []
    for row in raw["data"]:
        if not isinstance(row, dict) or not _valid_id(row.get("model_name")):
            continue
        if row.get("quota_type") != 0:
            continue  # fixed-price requests are not token prices
        applicable = [g for g in (row.get("enable_groups") or []) if isinstance(g, str)]
        ratios = [groups[g] for g in applicable if g in groups and _number(groups[g])]
        if not ratios or any(ratio != ratios[0] for ratio in ratios):
            continue  # no applicable group, or group rates disagree
        if not _number(row.get("model_ratio")) or not _number(row.get("completion_ratio")):
            continue
        cache, create = row.get("cache_ratio"), row.get("create_cache_ratio")
        if (cache is not None and not _number(cache)) \
                or (create is not None and not _number(create)):
            continue
        price_in = row["model_ratio"] * unit * ratios[0]
        rows.append({"id": row["model_name"], "input": price_in,
                     "output": price_in * row["completion_ratio"],
                     "cacheRead": 0 if price_in == 0 else (
                         price_in * cache if cache is not None else None),
                     "cacheWrite": 0 if price_in == 0 else (
                         price_in * create if create is not None else None),
                     "currency": "USD", "unit": "million-tokens"})
    return rows


def _normalize_source(name, data):
    if name == "roster":
        if not isinstance(data, dict) or not isinstance(data.get("data"), list) or data.get("success") is False:
            raise ValueError("invalid model roster")
        return data
    if name == "openrouter":
        rows = data.get("data") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError("invalid openrouter catalog")
        return [row for row in (_openrouter_row(item) for item in rows) if row]
    if name == "modelsDev":
        if isinstance(data, dict):
            return _modelsdev_rows(data)
        if isinstance(data, list):
            return data
        raise ValueError("invalid models.dev catalog")
    if name == "pricing" and isinstance(data, dict):
        return _detailed_pricing(data)
    if name == "providerMetadata" and isinstance(data, dict):
        if "official_pricing" in data:
            return _official_metadata(data)
        return _detailed_metadata(data)
    if not isinstance(data, list):
        raise ValueError(f"invalid {name} response")
    return data


def create_http_sources(urls, credential=None, timeout=5.0):
    """Map each catalog source name to an async callable returning its data."""
    sources = {}
    for name, url in urls.items():
        key = credential if name in _AUTHED_SOURCES else None

        async def fetch(name=name, url=url, key=key):
            data = await asyncio.to_thread(_get_json, url, key, timeout)
            if name == "pricing" and _newapi_envelope(data):
                # The ratio conversion needs the quota scale, which the
                # provider publishes alongside pricing at /api/status.
                parts = urllib.parse.urlsplit(url)
                status_url = f"{parts.scheme}://{parts.netloc}/api/status"
                status = await asyncio.to_thread(_get_json, status_url, key, timeout)
                return _crowllm_pricing(data, status)
            return _normalize_source(name, data)

        sources[name] = fetch
    return sources


# ---------------------------------------------------------------------------
# Production catalog endpoints, verified live 2026-12-17. When a provider
# points at its production base these are the shipped defaults; a
# catalogFixture entry overrides an individual source (the offline suites
# inject loopback fixtures that way), and any other base keeps the
# roster-only behavior.
# ---------------------------------------------------------------------------

_PRODUCTION = {
    "crowllm": {
        "base": "https://crowllm.com/v1",
        "urls": {
            "roster": "https://crowllm.com/v1/models",
            "pricing": "https://crowllm.com/api/pricing",
            "providerMetadata": "https://crowllm.com/api/pricing",
            "openrouter": "https://openrouter.ai/api/v1/models",
            "modelsDev": "https://models.dev/api.json",
        },
    },
    "nanogpt": {
        "base": "https://api.nano-gpt.com/api/v1",
        "urls": {
            "roster": "https://api.nano-gpt.com/api/v1/models?detailed=true",
            "pricing": "https://api.nano-gpt.com/api/v1/models?detailed=true",
            "providerMetadata": "https://api.nano-gpt.com/api/v1/models?detailed=true",
        },
    },
    "synthetic": {
        "base": "https://api.synthetic.new/openai/v1",
        "urls": {
            "roster": "https://api.synthetic.new/openai/v1/models",
            "pricing": "https://api.synthetic.new/openai/v1/models",
            "providerMetadata": "https://api.synthetic.new/openai/v1/models",
        },
    },
}

_FIXTURE_KEYS = (("pricing", "pricing"), ("providerMetadata", "metadata"),
                 ("openrouter", "openrouter"), ("modelsDev", "modelsdev"))


def catalog_urls(provider, provider_url, fixture=None):
    """Resolve the catalog source URLs for one provider instance."""
    production = _PRODUCTION.get(provider)
    if production and (provider_url or "").rstrip("/") == production["base"]:
        urls = dict(production["urls"])
    else:
        urls = {"roster": (provider_url or "").rstrip("/") + "/models"}
    for name, key in _FIXTURE_KEYS:
        if fixture and fixture.get(key):
            urls[name] = fixture[key]
    return urls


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

_REQUIRED_SOURCES = ("roster", "pricing", "providerMetadata")
_OPTIONAL_SOURCES = ("openrouter", "modelsDev")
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
        data = {
            "roster": required["roster"],
            "pricing": self._or_empty(required.get("pricing", _FAILED)),
            "providerMetadata": self._or_empty(required.get("providerMetadata", _FAILED)),
            "openrouter": optional.get("openrouter", []),
            "modelsDev": optional.get("modelsDev", []),
            "cached": self._cached_rows(),
        }
        try:
            return build_catalog(data)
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

    def _cached_rows(self):
        if self._cache is None:
            return []
        rows = []
        for name in ("openrouter", "modelsdev"):
            try:
                entry = self._cache.read(name)
            except Exception:
                entry = None
            if entry:
                rows.extend(entry.get("rows") or [])
        return rows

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
