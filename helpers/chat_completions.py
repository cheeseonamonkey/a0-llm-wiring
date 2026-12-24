"""OpenAI Chat Completions transport for A0Lite: the wire protocol only.

This is the family's compatibility surface. Chat Completions is the older
OpenAI API, but it is the one most OpenAI-compatible providers actually
speak, so a0_llm_wiring carries it natively next to the newer Responses API:
same provider lifecycle, same stage-hook shape, no translation layer in
between.

Pure, provider-agnostic, host-agnostic: no A0Lite imports at module level,
no provider identities, no UI. The HTTP/SSE request pump is shared with
the Responses helper (``openai_responses._request``) -- one implementation
of bounded reads, redirect rejection, credential redaction and transient
error mapping for both OpenAI surfaces. What lives here is only what is
genuinely Chat-Completions-specific: the message shape (already the wire
shape, so conversion is a normalizing pass), the payload, and the
streaming-chunk grammar (``choices[].delta`` instead of typed events).

Semantics mirror the other transports: streams text through ``on_text``,
returns the assistant message dict with ``tool_calls`` when the model
called tools, publishes usage into ``llm.usage`` with the standard keys,
raises the host's ``Unavailable`` for transient failures so the native
patient retry applies.
"""
import asyncio
import json
import threading

from .openai_responses import _request, normalize_overflow_message


def convert_messages(messages):
    """A0Lite chat messages -> Chat Completions wire messages.

    The host's message list already uses the Chat Completions roles; this
    stage normalizes each entry to the wire fields (dropping host-local
    extras such as ``_extras``) and is the labelled stage providers shape
    with the wiring's ``chat_input`` target.
    """
    converted = []
    for message in messages or ():
        if not isinstance(message, dict):
            continue
        entry = {"role": message.get("role", "user"),
                 "content": message.get("content", "")}
        if message.get("tool_calls"):
            entry["tool_calls"] = message["tool_calls"]
        if message.get("role") == "tool" and message.get("tool_call_id"):
            entry["tool_call_id"] = message["tool_call_id"]
        if message.get("name"):
            entry["name"] = message["name"]
        converted.append(entry)
    return converted


def build_payload(provider, model, messages, tools):
    """Assemble the Chat Completions request body from host state."""
    body = getattr(provider, "body", {}) or {}
    section = body.get("openai")
    config = section if isinstance(section, dict) else {}
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        # Ask for the usage block in the final chunk so the host's token
        # counting keeps working, like the other transports.
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = [
            {"type": "function",
             "function": {"name": t.get("name", ""),
                          "description": t.get("description", ""),
                          "parameters": t.get("parameters") or
                          {"type": "object", "properties": {}}}}
            for t in tools if isinstance(t, dict) and t.get("name")
        ]
    temp = body.get("temperature", config.get("temperature"))
    if temp is not None:
        payload["temperature"] = temp
    max_tokens = config.get("max_output_tokens") or body.get("max_tokens")
    if max_tokens:
        payload["max_tokens"] = max_tokens
    metadata = body.get("metadata")
    if isinstance(metadata, dict):
        payload["metadata"] = metadata
    return payload


async def chat_completions(provider, model, messages, on_text, tools, *,
                           converter=None, payload_builder=None):
    """APIS entry: stream one Chat Completions completion.

    Conversion and payload stages are the wiring's ``@extensible`` named
    hooks (``chat_input`` / ``chat_payload``), so provider plugins shape
    them with the class decorators or with ``@before`` / ``@after``
    without importing this plugin.
    """
    from core import config
    from extensions import llm

    key = config.resolve(provider.key) or None
    if not key:
        raise RuntimeError(f"{provider.name}: API key required; set the provider key")

    converted = (converter or convert_messages)(messages)
    payload = (payload_builder or build_payload)(provider, model, converted, tools)

    url = provider.url.rstrip("/") + "/chat/completions"
    headers = {name: config.resolve(value)
               for name, value in (getattr(provider, "headers", None) or {}).items()}
    headers["Content-Type"] = "application/json"
    headers["Authorization"] = f"Bearer {key}"

    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def receive():
        try:
            for data in _request(url, headers, payload, 600):
                loop.call_soon_threadsafe(queue.put_nowait, data)
        except BaseException as error:
            loop.call_soon_threadsafe(queue.put_nowait, error)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=receive, daemon=True).start()

    text_parts = []
    tool_calls = {}
    usage = {}
    finish_reason = None
    error = None
    saw_chunk = False

    while True:
        event = await queue.get()
        if event is None:
            break
        if isinstance(event, BaseException):
            error = event
            break
        try:
            event = json.loads(event)
        except ValueError as exc:
            error = RuntimeError(f"{provider.name}: malformed stream event: {exc}")
            break
        if event.get("error"):
            detail = event["error"] or {}
            error = RuntimeError(normalize_overflow_message(
                detail.get("message") or "OpenAI stream error"))
            break
        saw_chunk = True
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices") or ():
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if content:
                text_parts.append(content)
                on_text(content)
            for fragment in delta.get("tool_calls") or ():
                index = fragment.get("index", 0)
                call = tool_calls.setdefault(index, {
                    "id": fragment.get("id") or "", "type": "function",
                    "function": {"name": "", "arguments": ""}})
                if fragment.get("id"):
                    call["id"] = fragment["id"]
                function = fragment.get("function") or {}
                if function.get("name"):
                    call["function"]["name"] += function["name"]
                if function.get("arguments"):
                    call["function"]["arguments"] += function["arguments"]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    if error is not None:
        raise error
    if not saw_chunk:
        raise RuntimeError(f"{provider.name}: stream ended without any completion chunk")

    reply = {"role": "assistant", "content": "".join(text_parts)}
    if tool_calls:
        reply["tool_calls"] = [tool_calls[index] for index in sorted(tool_calls)]
    reply["stopReason"] = {"stop": "end_turn", "tool_calls": "tool_use",
                           "length": "max_tokens"}.get(finish_reason, finish_reason or "end_turn")
    if not tool_calls:
        reply.pop("tool_calls", None)

    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    llm.usage.clear()
    llm.usage.update({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": int(usage.get("total_tokens") or prompt + completion),
        "cache_read_input_tokens":
            int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
    })
    return reply
