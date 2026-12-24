# A0Lite LLM Wiring
[![A0 Lite Plugin](https://api.agent-zero.ai/lite/plugins/badge.svg?repo=cheeseonamonkey/llm_wiring)](https://www.agent-zero.ai/p/lite/plugins/?repo=cheeseonamonkey/llm_wiring)

`cheeseonamonkey/llm_wiring` is an A0Lite plugin that gives provider plugins
three native transports and one provider-lifecycle surface, behind a
class-first decorator API: a provider is one Python file with one class —
values as class attributes, behaviours as labelled methods.

It is built for people writing **provider plugins**: depend on the wiring,
write the class, and keep provider-specific protocol/policy code in your own
plugin.

## Why does it matter

The family's older generation routed every provider through a translation
layer (LiteLLM): one internal message shape, translated to and from each
provider's API. Translation layers cost fidelity, and fidelity is output
quality:

- Parameters the translation does not know are dropped or defaulted —
  reasoning effort and thinking configuration are exactly the kind of
  fields that vanish, and they change what the model produces.
- Anthropic's thinking blocks must be passed back to the API
  [unchanged, signatures included](https://platform.claude.com/docs/en/build-with-claude/extended-thinking),
  or the next turn degrades or errors; a translation round-trip that
  re-serializes content blocks mangles them.
- Anthropic carries the system prompt as a
  [top-level `system` parameter](https://platform.claude.com/docs/en/api/messages),
  separate from the message list; folding it into the messages changes
  how the API treats it, including for
  [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).
- Tool-call shapes, cache fields and model names get silently remapped
  to whatever the middle layer prefers.

These are this project's own findings from running the translated
generation, stated against the vendors' documented behaviour above.
Native wiring removes the middle layer: each surface speaks its own API
directly, with its native parameters intact, and the lifecycle (verified
catalogs, selection, preflight) is shared instead of re-implemented per
provider.

## The three surfaces

Pick by what the provider's API actually is:

| `api` value | Surface | Choose it when |
|---|---|---|
| `openai-responses` | OpenAI Responses — the **newer** OpenAI API | The provider speaks Responses natively |
| `openai-chat` | OpenAI Chat Completions — the **compatibility** surface | The provider is OpenAI-compatible; most are, and most speak Chat Completions, not Responses |
| `anthropic-messages` | Anthropic Messages | The provider speaks Anthropic's Messages API |

The Anthropic surface is the same shape with a few more mapping points:
the session-wide system prompt is a top-level parameter of the
[Messages API](https://platform.claude.com/docs/en/api/messages), so it
gets its own label (`@system`), alongside the sanitize step and the
thinking/signature handling the transport already performs. The plugin
does **not** replace A0Lite's native `chat` transport; `openai-chat` is
this wiring's own stage-hooked Chat Completions transport, and the two
coexist.

## Installation

Requires [A0 Lite](https://github.com/agent0ai/a0lite) 0.19 or newer, below 1.0.

```sh
a0lite plugins install -y cheeseonamonkey/llm_wiring
```

If a session is already running, use `/reload` to load the plugin. The plugin lands as `plugins/cheeseonamonkey/llm_wiring/`.

Manifest:

```json
{
  "name": "cheeseonamonkey/llm_wiring",
  "title": "LLM Wiring",
  "description": "Extensible OpenAI Responses, Chat Completions and Anthropic Messages transports for A0Lite",
  "version": "0.1.0",
  "a0lite": ">=0.19"
}
```

Enabled plugins are imported by A0Lite at startup (`extensions/*.py`). This
plugin registers APIs/hooks at import time and performs no startup network
requests.

## Build a provider (one file, one class)

A provider plugin is `plugin.json` plus one extension file. The manifest
depends on the wiring:

```json
{
  "name": "yourname/example_provider",
  "title": "Example Provider",
  "version": "0.1.0",
  "a0lite": ">=0.19",
  "dependencies": {
    "cheeseonamonkey/llm_wiring": ">=0.1,<0.2"
  }
}
```

The whole provider integration is the extension file:

```python
# extensions/example_provider.py
from plugins.cheeseonamonkey.llm_wiring.extensions.decorators import (
    Provider, catalog, preflight)


class Example(Provider):
    name = "example"
    title = "Example"
    url = "https://api.example.com/v1"
    key = "$EXAMPLE_API_KEY"
    api = "openai-responses"

    @catalog
    async def models(self):
        return [
            {"id": "example/model-a", "contextWindow": 128000, "maxOutput": 16000},
            {"id": "example/model-b", "contextWindow": 64000, "maxOutput": 8000},
        ]

    @preflight
    async def check(self, model, row):
        if model == "example/model-b":
            raise RuntimeError("model-b is not callable yet")
```

That is the entire authoring surface. The class attributes become the
provider's preset defaults (user-configured values always win). The
optional `body` and `headers` attributes are preset defaults too. When
both the class default and user value for a key are dictionaries, they
are merged shallowly and user keys win; nested dictionaries are not
recursively merged. The
labelled methods are mapped onto the wiring's lifecycle by the adapter —
provider-name filtering, hook ordering, result plumbing and fail-closed
semantics are handled inside the wiring, once. You never touch `@after`,
target strings, order numbers, or `call.args` / `call.result`.

The same class shape serves the other surfaces — only `api` changes,
plus the labels that surface offers. For Anthropic, the session-wide
system prompt is one more label:

```python
    @system
    def session_prompt(self, system, messages):
        return "You are the example assistant."
```

### Decorator reference

Lifecycle (all surfaces):

| Label | Method shape | Maps to |
|---|---|---|
| `@catalog` | `models(self) -> list[ModelRow] \| dict` or `models(self, provider) -> ...` | `providers.catalog` |
| `@preflight` | `check(self, model, row) -> None` (raise to block) | `providers.preflight` |
| `@selection` | `decide(self, model, row) -> bool \| None` or `decide(self, model, row, rows) -> ...` | `providers.validate_selection` |
| `@context_window` | `limits(self, model, row) -> int \| None` | `providers.context_window` |

A `@context_window` method may return `None` or a positive non-`bool` `int`;
invalid results leave the wiring's row-derived value unchanged.

Stage labels (return a replacement, or `None` to keep the stage result):

| Label | Method shape | Maps to |
|---|---|---|
| `@responses_input` | `(instructions, items)` | `wiring.responses_input` |
| `@responses_payload` | `(provider, model, payload)` | `wiring.responses_payload` |
| `@chat_input` | `(messages)` | `wiring.chat_input` |
| `@chat_payload` | `(provider, model, payload)` | `wiring.chat_payload` |
| `@messages_input` | `(system, messages)` | `wiring.messages_input` |
| `@messages_payload` | `(provider, model, system, payload)` | `wiring.messages_payload` |
| `@messages_sanitize` | `(payload)` | `wiring.messages_sanitize` |
| `@system` | `(system, messages) -> str \| None` | `wiring.messages_input` (system only) |

`ModelRow` is a TypedDict (`id` required; `selectable`, `contextWindow`,
`maxOutput`, `description` optional) — the decorators module is fully
type-annotated with docstrings and a `py.typed` marker, so editors and
agents get the shapes from autocomplete instead of from this page.

### Overriding the transport (the Cohere shape)

The class path is the default, not a cage. A provider whose protocol
fits neither OpenAI nor Anthropic shapes — Cohere is the family's
example, with its own native v2 Chat API — keeps the class, the values
and the lifecycle labels, and overrides only the transport:

```python
class CohereShaped(Provider):
    name = "cohereshaped"
    title = "Cohere-shaped"
    url = "https://api.example.com"
    key = "$EXAMPLE_API_KEY"
    api = "example-native-v2"          # a custom transport name

    @catalog
    async def models(self):
        return [{"id": "example/command-a", "contextWindow": 128000}]

    @transport
    async def send(self, provider, model, messages, on_text, tools):
        ...  # the provider's own wire protocol, APIS entry shape
```

`@transport` registers the method under the class's `api` name. It
cannot replace the wiring's own three surfaces — shape those with the
stage labels instead.

## The underlying contract (string targets)

The decorators are an adapter over A0Lite's named hook targets, which
remain the stable contract; raw `@after` / `@before` hooks against them
keep working alongside class providers.

Provider lifecycle namespace:
`plugins.cheeseonamonkey.llm_wiring.extensions.providers.<name>`

| Target | Purpose | Expected behavior |
|---|---|---|
| `presets(settings)` | Contribute provider defaults | Merge defaults without overriding user config |
| `catalog(provider, settings)` | Return verified model catalog | Exact IDs; verified/selectable rows only |
| `validate_selection(provider, model, rows)` | Provider-specific selection rule | Reject unavailable models |
| `preflight(provider, model, row)` | Final inference safety check | Raise before outbound request |
| `context_window(provider, model, row)` | Expose verified context window (tokens) | Metadata only; never adjusts host limits/compaction |

Transport stage namespace:
`plugins.cheeseonamonkey.llm_wiring.extensions.wiring.<name>`

- Responses ([API reference](https://developers.openai.com/api/reference/resources/responses)):
  `responses_input(messages)`, `responses_payload(provider, model, instructions, items, tools, reasoning_level)`,
  `responses(provider, model, messages, on_text, tools)`
- Chat Completions ([API reference](https://developers.openai.com/api/reference/resources/chat)):
  `chat_input(messages)`, `chat_payload(provider, model, messages, tools)`,
  `chat(provider, model, messages, on_text, tools)`
- Anthropic Messages: `messages_input(messages)`,
  `messages_payload(provider, model, system, messages, tools, reasoning_level)`,
  `messages_sanitize(payload)`, `messages(provider, model, messages, on_text, tools)`

Catalog shape (what `@catalog` dicts and raw hooks return):

```python
{
  "availability": "verified",
  "models": [
    {"id": "exact-wire-id", "selectable": True, "description": "optional",
     "contextWindow": 128000, "maxOutput": 8192}
  ]
}
```

Rules:

- Exact model IDs are wire IDs; do not normalize/alias silently.
- A fresh verified catalog replaces stale snapshots.
- Unverified/malformed catalogs must fail closed.
- Selection must be verified before `/model` save and before direct `config.save()`.
- Preflight must run before inference and block outbound POSTs on failure.
- Unrelated providers must remain unaffected.

## Safety and limitations

- **Streaming vs webhooks (spec boundary):** the transports registered here
  are the real-time SSE paths. Neither OpenAI nor Anthropic delivers
  real-time messages via webhooks (OpenAI webhooks serve the background/batch
  flow; Anthropic's exist only for the Message Batches API). This plugin does
  not implement webhook endpoints.
- A0Lite plugin dependencies are warnings, not hard load-order enforcement.
  A provider plugin must hide/disable itself when required wiring is absent.
- Catalog verification may perform network requests when a provider catalog
  hook does so; tests should use loopback fixtures.
- Loopback/fixture verification is not authenticated live-provider verification.

## Development

```bash
cd a0-plugins.zip/a0lite-wiring
python3 -m unittest discover -s tests
```

- Runtime plugin code is stdlib + A0Lite host modules only.
- Real-loader host tests use the pinned A0Lite reference checkout
  (`tests/host_driver.py`); see `AGENTS.md` for the full build/test guide.

## Status

- Three native surfaces registered: `openai-responses`, `openai-chat`,
  `anthropic-messages`; host `chat` untouched.
- Class-first decorator authoring (`plugin/extensions/decorators.py`) with
  focused unit tests and real-loader provider fixtures.
- Provider lifecycle (`providers.*`): implemented and exercised by the
  real-loader host tests.

## Plugin family

Part of the cheeseonamonkey A0/A0Lite plugin family — genuine wiring on the
host's own seams; nothing replaces stock behaviour.

Published from this family:

- `cheeseonamonkey/llm_wiring` — this plugin: shared LLM wiring (OpenAI
  Responses, Chat Completions and Anthropic Messages transports plus the
  provider-lifecycle decorator surface).
- `cheeseonamonkey/crowllm` — CrowLLM's OpenAI-compatible model gateway,
  extending llm_wiring.
- `cheeseonamonkey/nanogpt` — NanoGPT's OpenAI-compatible model API,
  extending llm_wiring.
- `cheeseonamonkey/synthetic` — Synthetic OpenAI-compatible API and hosted
  model catalog, extending llm_wiring.
- `cheeseonamonkey/thinkingmachines` — Thinking Machines (Tinker Serving)
  provider, extending llm_wiring.

The older 0.14-generation wiring packages (`a0lite-openai-wiring`,
`a0lite-anthropic-wiring`) and the remaining provider packages (cohere,
llm7, opengateway, orca, regolo) are not published; llm_wiring is the
combined wiring the current providers extend.

Built for [A0Lite](https://github.com/agent0ai/a0lite) by
[agent0ai](https://github.com/agent0ai).

Repository: https://github.com/cheeseonamonkey/llm_wiring

---

*by [cheeseonamonkey](https://github.com/cheeseonamonkey)*
![](https://cheeseonamonkey.goatcounter.com/count?p=/readme/llm_wiring)
