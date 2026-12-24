"""Typed option enums for catalog rows and request shaping.

Values are the wire strings vendors actually use. Catalog rows accept an enum
member or its exact string; unknown values fail closed (``require`` raises)
rather than being dropped silently. Anthropic's ``thinking.type`` is
``adaptive`` on current models; ``enabled`` (the legacy ``budget_tokens``
shape) is retained only for older servers. See the platform docs linked from
``AGENTS.md``.
"""
from __future__ import annotations

from enum import Enum
from typing import Any


class ReasoningEffort(str, Enum):
    """How much reasoning a model may spend (OpenAI ``reasoning.effort``)."""
    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class ThinkingMode(str, Enum):
    """Anthropic ``thinking.type``: adaptive is current; enabled is legacy."""
    ADAPTIVE = "adaptive"
    ENABLED = "enabled"
    DISABLED = "disabled"


class Verbosity(str, Enum):
    """Output verbosity (OpenAI ``verbosity``)."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ApiSurface(str, Enum):
    """The three wiring surfaces, for ``api`` validation."""
    OPENAI_RESPONSES = "openai-responses"
    OPENAI_CHAT = "openai-chat"
    ANTHROPIC_MESSAGES = "anthropic-messages"


def member(enum: type[Enum], value: Any) -> Enum | None:
    """Return the member for an enum member or exact string, else ``None``."""
    if isinstance(value, enum):
        return value
    if isinstance(value, str):
        try:
            return enum(value)
        except ValueError:
            return None
    return None


def require(enum: type[Enum], value: Any, *, field: str) -> Enum:
    """Return the member or raise ``ValueError`` (fail closed)."""
    found = member(enum, value)
    if found is None:
        allowed = ", ".join(item.value for item in enum)
        raise ValueError(f"{field} must be one of [{allowed}], got {value!r}")
    return found