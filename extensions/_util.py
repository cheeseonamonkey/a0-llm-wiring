"""Shared micro-helpers for a0_llm_wiring internals (no A0Lite host imports)."""
from __future__ import annotations

import asyncio
from typing import Any


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


async def maybe_await(value: Any) -> Any:
    if asyncio.iscoroutine(value) or hasattr(value, "__await__"):
        return await value
    return value
