# a0-llm-wiring

Native LLM wiring for A0 Lite. OpenAI Responses, OpenAI Chat Completions and Anthropic Messages, each spoken in its own shape — no translation layer in the middle.

Translation layers drop what they don't know, and what they drop is the stuff that changes the answer: reasoning settings, Anthropic's thinking blocks and their signatures, the system prompt that Messages carries as its own parameter. Here those stay intact end to end.

Providers are written on top of it. One file, one class:

```python
# extensions/example_provider.py
from plugins.cheeseonamonkey.a0_llm_wiring.extensions.decorators import (
    Provider, catalog, preflight)


class Example(Provider):
    name = "example"
    title = "Example"
    url = "https://api.example.com/v1"
    key = "$EXAMPLE_API_KEY"
    api = "openai-chat"

    @catalog
    async def models(self):
        return [{"id": "example/model-a", "contextWindow": 128000}]
```

Values are class attributes. Behaviour is labelled methods: `@catalog`, `@preflight`, `@selection`, `@context_window`, the per-surface stage labels, and `@transport` when a provider's protocol fits none of the three surfaces. Hook targets, ordering and plumbing are the wiring's problem, not yours.

The three surfaces are `openai-responses` (the newer OpenAI API), `openai-chat` (Chat Completions — what most OpenAI-compatible providers actually speak) and `anthropic-messages`.

Needs A0 Lite 0.19 or newer, below 1.0. Its tests run on loopback fixtures, not live providers.

```sh
a0lite plugins install -y cheeseonamonkey/a0-llm-wiring
```

If a session is already running, `/reload` loads it. The providers on top of this — nanogpt, crowllm, synthetic, thinkingmachines — are each a single file like the example above.

![](https://cheeseonamonkey.goatcounter.com/count?p=/readme/a0-llm-wiring)
