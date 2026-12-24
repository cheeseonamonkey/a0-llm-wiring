"""Catalog row schema, normalization and validation.

One place for the row shape that ``@catalog`` returns, raw lifecycle hooks
return, and the decorator typing shares. Unknown extra fields are preserved
(forward compatibility); the validated fields below are rejected when present
and malformed. The wiring never adjusts host limits or compaction -- context
windows are metadata only.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from ._util import is_int as _is_int
from .enums import ReasoningEffort, ThinkingMode, require


class ModelRow(TypedDict, total=False):
    """One verified catalog row.

    ``id`` is the exact wire id. ``selectable`` defaults to ``True`` when a
    ``@catalog`` method omits it. ``contextWindow`` / ``maxOutput`` are the
    metadata the host may use. ``reasoning`` / ``thinking`` list the modes
    the model supports (empty list = not supported); ``capabilities``,
    ``pricing`` and ``benchmarks`` carry optional provider metadata.
    """

    id: str
    selectable: bool
    contextWindow: int
    maxOutput: int
    description: str
    reasoning: list[ReasoningEffort]
    thinking: list[ThinkingMode]
    capabilities: dict
    pricing: dict
    benchmarks: dict | None



def normalize_catalog(result: Any) -> dict:
    """Wrap a list of rows into a verified catalog; pass dicts through."""
    if isinstance(result, dict):
        return result
    rows = []
    for row in result:
        row = dict(row)
        row.setdefault("selectable", True)
        rows.append(row)
    return {"availability": "verified", "models": rows}


def _validate_row(model_id: str, row: Mapping) -> None:
    for field in ("contextWindow", "maxOutput"):
        value = row.get(field)
        if value is None:
            continue
        if not _is_int(value) or value <= 0:
            raise ValueError(f"catalog {field} must be positive int: {model_id}")

    reasoning = row.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, (list, tuple)):
            raise ValueError(f"catalog reasoning must be a list: {model_id}")
        for item in reasoning:
            require(ReasoningEffort, item, field=f"catalog reasoning[{model_id}]")

    thinking = row.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, (list, tuple)):
            raise ValueError(f"catalog thinking must be a list: {model_id}")
        for item in thinking:
            require(ThinkingMode, item, field=f"catalog thinking[{model_id}]")

    for field in ("capabilities", "pricing"):
        value = row.get(field)
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(f"catalog {field} must be an object: {model_id}")

    benchmarks = row.get("benchmarks")
    if benchmarks is not None and not isinstance(benchmarks, Mapping):
        raise ValueError(f"catalog benchmarks must be an object or null: {model_id}")


def validate_catalog(catalog: Any) -> dict[str, dict]:
    """Validate a verified catalog and return {exact_id: row}."""
    if not isinstance(catalog, Mapping):
        raise TypeError("catalog must be an object")
    if catalog.get("availability") != "verified":
        raise ValueError("catalog availability must be 'verified'")
    models = catalog.get("models")
    if not isinstance(models, list):
        raise TypeError("catalog.models must be a list")
    rows: dict[str, dict] = {}
    for row in models:
        if not isinstance(row, Mapping):
            raise TypeError("catalog model row must be an object")
        model_id = row.get("id")
        if not isinstance(model_id, str) or not model_id or model_id.strip() != model_id:
            raise ValueError("catalog model id must be a non-empty exact string")
        if model_id in rows:
            raise ValueError(f"duplicate catalog model id: {model_id}")
        selectable = row.get("selectable")
        if not isinstance(selectable, bool):
            raise ValueError(f"catalog selectable must be bool: {model_id}")
        _validate_row(model_id, row)
        rows[model_id] = dict(row)
    return rows