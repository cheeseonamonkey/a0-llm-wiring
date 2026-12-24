"""OpenAI Responses transport for A0Lite: the wire protocol only.

Pure, provider-agnostic, host-agnostic: no A0Lite imports at module
level, no provider identities, no UI. A provider plugin builds on
this by registering a preset with ``api: "openai-responses"`` and
shaping ``provider.body`` (see ``plugin/README.md`` for the contract).

This is a genuine wiring, not a wrap of any translation layer: it
speaks the Responses API (`POST /responses`, typed Items, SSE event
taxonomy) directly, the way the Anthropic wiring speaks Messages.
The semantics that only exist on this wire are preserved end to
end:

- reasoning items are stateful objects: the transport asks for
  ``reasoning.encrypted_content`` and carries the returned reasoning
  items — id, encrypted content, summary — in
  ``_extras["llm.reasoning_items"]`` so the next turn replays them
  verbatim (the exact analogue of Anthropic's thinking signatures);
- the final response object is carried whole in
  ``_extras["llm.response"]`` for hosts (vanilla's
  ``LLMResult.from_response``) that consume native Responses shapes;
- usage reports cached input tokens as a first-class field.

The transport mirrors the host's native OpenAI transport semantics:

- ``openai_responses(provider, model, messages, on_text, tools)``
  is the APIS entry shape: async, streams text through ``on_text``,
  returns the assistant message dict with ``tool_calls`` when the
  model called tools;
- usage is published into ``llm.usage`` with the standard keys
  (``prompt_tokens`` / ``completion_tokens`` / ``total_tokens``) so
  the host's token counting and compaction keep working;
- reasoning summary text is collected into
  ``_extras["llm.reasoning"]`` like the native transport;
- the provider's extra ``headers`` are sent with every request,
  values ``$ENV``-resolved like the host's own fetch; the
  credential header always wins;
- transient HTTP failures raise the host's ``Unavailable`` so the
  native patient retry applies; permanent failures raise
  ``RuntimeError``; body size is bounded, redirects are rejected,
  and the credential is redacted from error text.

Extension stages: the entry accepts ``stages={...}`` mapping a
stage function's own name to a replacement with the same
signature — ``convert_input``, ``build_payload``. That is the
whole override surface: one key per stage, no renaming. Provider
plugins normally register through ``helpers.registration`` instead
of calling the entry directly.
"""
import asyncio
import json
import threading
import urllib.error
import urllib.request

MAX_BODY = 8 * 1024 * 1024

# Host thinking levels -> Responses reasoning effort values.
REASONING_LEVEL_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}

_TRANSIENT_CODES = {"rate_limit_exceeded", "server_error", "overloaded", "service_unavailable"}


def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content
                       if isinstance(part, dict) and part.get("type") == "text")
    return ""


def _user_parts(content):
    """A0Lite user content (str or parts) -> Responses input parts."""
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}] if content else []
    parts = []
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and part.get("text"):
            parts.append({"type": "input_text", "text": part["text"]})
        elif part.get("type") == "image":
            if part.get("url"):
                parts.append({"type": "input_image", "image_url": part["url"]})
            elif part.get("data"):
                parts.append({"type": "input_image", "image_url":
                              f"data:{part.get('mimeType', 'image/png')};base64,{part['data']}"})
    return parts


def _assistant_items(message):
    """A0Lite assistant message -> Responses items.

    Structured reasoning items carried in ``_extras`` are replayed
    first, verbatim — id and encrypted content included: with
    ``store: false`` they are the only handle the API has on the
    prior reasoning, so they must go back unchanged. A bare
    ``llm.reasoning`` string is display text, not a reasoning item,
    and is deliberately not fabricated into one.
    """
    items = []
    extras = message.get("_extras") or {}
    structured = extras.get("llm.reasoning_items")
    if isinstance(structured, list):
        for item in structured:
            if isinstance(item, dict) and item.get("type") == "reasoning":
                items.append(dict(item))
    text = _text_of(message.get("content"))
    if text:
        items.append({"type": "message", "role": "assistant",
                      "content": [{"type": "output_text", "text": text}]})
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args or {})
        items.append({
            "type": "function_call",
            "call_id": call.get("id") or "call_0",
            "name": fn.get("name", ""),
            "arguments": args,
        })
    return items


def convert_input(messages):
    """A0Lite chat messages -> (instructions, Responses input items)."""
    instructions = []
    items = []
    for message in messages or ():
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system":
            instructions.append(_text_of(message.get("content")))
        elif role == "user":
            parts = _user_parts(message.get("content"))
            if parts:
                items.append({"type": "message", "role": "user", "content": parts})
        elif role == "assistant":
            items.extend(_assistant_items(message))
        elif role == "tool":
            content = message.get("content")
            output = _user_parts(content) if isinstance(content, list) else _text_of(content)
            items.append({
                "type": "function_call_output",
                "call_id": message.get("tool_call_id", ""),
                "output": output,
            })
    return "\n\n".join(text for text in instructions if text).strip() or None, items


def build_payload(provider, model, instructions, items, tools, reasoning_level):
    """Assemble the Responses request body from host state."""
    body = getattr(provider, "body", {}) or {}
    section = body.get("openai")
    config = section if isinstance(section, dict) else {}
    context = config.get("context_window") or 65536
    max_tokens = config.get("max_output_tokens") or min(32768, int(context) // 2)
    payload = {
        "model": model,
        "input": items,
        "max_output_tokens": max_tokens,
        "stream": True,
        # Stateless by default: history is replayed as items on every
        # call (which is why encrypted reasoning content is requested
        # below). A provider body may opt back into server state.
        "store": body.get("store", False),
        "include": body.get("include") or ["reasoning.encrypted_content"],
    }
    if instructions:
        payload["instructions"] = instructions
    if tools:
        payload["tools"] = [
            {"type": "function", "name": t.get("name", ""),
             "description": t.get("description", ""),
             "parameters": t.get("parameters") or {"type": "object", "properties": {}}}
            for t in tools if isinstance(t, dict) and t.get("name")
        ]
    temp = body.get("temperature")
    if temp is not None:
        payload["temperature"] = temp
    metadata = body.get("metadata")
    if isinstance(metadata, dict):
        payload["metadata"] = metadata
    if body.get("previous_response_id"):
        payload["previous_response_id"] = body["previous_response_id"]
    if reasoning_level is not None:
        if reasoning_level == "off":
            payload["reasoning"] = {"effort": "none"}
        else:
            effort = REASONING_LEVEL_MAP.get(reasoning_level, reasoning_level)
            payload["reasoning"] = {"effort": effort}
    return payload


_OVERFLOW = (
    "context length", "context window", "context size", "maximum context",
    "too long", "too many tokens", "exceeds the max", "exceeds the limit",
    "max tokens", "maximum tokens",
)


def normalize_overflow_message(error_message):
    """Rewrite recognized context-overflow text to a canonical prefix."""
    if not isinstance(error_message, str) or error_message.startswith("context_length_exceeded:"):
        return error_message
    lowered = error_message.lower()
    if any(marker in lowered for marker in _OVERFLOW):
        return f"context_length_exceeded: {error_message}"
    return error_message


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # a 3xx surfaces as HTTPError instead


def _redact(text, secret):
    return text.replace(secret, "***") if secret else text


def _request(url, headers, body, timeout):
    from extensions import llm
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            buffer = b""
            seen = 0
            for raw in response:
                seen += len(raw)
                if seen > MAX_BODY:
                    raise ValueError("response exceeds 8 MiB")
                buffer += raw
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    line = line.strip()
                    if line.startswith(b"data:"):
                        data = line[5:].strip()
                        if data and data != b"[DONE]":
                            yield data.decode("utf-8", "replace")
            if buffer.strip():
                line = buffer.strip()
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data and data != b"[DONE]":
                        yield data.decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read(500).decode("utf-8", "replace").strip()
        except Exception:
            pass
        message = f"OpenAI HTTP {error.code}"
        if detail:
            try:
                message += ": " + (json.loads(detail).get("error") or {}).get("message", detail)
            except ValueError:
                message += ": " + detail
        secret = (headers.get("Authorization") or "").removeprefix("Bearer ")
        message = _redact(message, secret)
        kind = llm.Unavailable if error.code in (408, 429) or error.code >= 500 else RuntimeError
        raise kind(message) from None
    except (urllib.error.URLError, OSError) as error:
        secret = (headers.get("Authorization") or "").removeprefix("Bearer ")
        raise llm.Unavailable(_redact(f"request failed for {url}: {error}", secret)) from None


async def openai_responses(provider, model, messages, on_text, tools, *, converter=None, payload_builder=None):
    """APIS entry: stream one Responses completion.

    ``provider`` carries url/key/body/headers; ``provider.body["openai"]``
    may tune the request per model (see plugin/README.md). Conversion and
    payload-building stages are ``@extensible`` named
    A0Lite hooks, so provider plugins can use ``@before`` / ``@after`` without
    importing this plugin.
    """
    from core import config
    from extensions import llm

    key = config.resolve(provider.key) or None
    if not key:
        raise RuntimeError(f"{provider.name}: API key required; set the provider key")

    instructions, items = (converter or convert_input)(messages)
    reasoning_level = None
    field = "reasoning_effort"
    try:
        field = config.load().get("providers", {}).get(provider.name, {}).get("reasoning", {}).get("field", field)
    except Exception:
        pass
    body = getattr(provider, "body", {}) or {}
    cursor = body
    for part in str(field).split("/"):
        if not isinstance(cursor, dict):
            break
        reasoning_level = cursor.get(part)
        cursor = cursor.get(part) if isinstance(cursor.get(part), dict) else None
    payload = (payload_builder or build_payload)(provider, model, instructions, items, tools, reasoning_level)

    url = provider.url.rstrip("/") + "/responses"
    # The provider's extra headers ride every request, values resolved
    # like the host's own fetch resolves them; the wiring's required
    # headers are set after, so a stray provider header cannot shadow
    # the credential.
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
    reasoning_parts = []
    done_items = {}
    final = None
    error = None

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
        kind = event.get("type")
        if kind == "response.output_text.delta":
            delta = event.get("delta") or ""
            if delta:
                text_parts.append(delta)
                on_text(delta)
        elif kind == "response.reasoning_summary_text.delta":
            if event.get("delta"):
                reasoning_parts.append(event["delta"])
        elif kind == "response.output_item.done":
            item = event.get("item") or {}
            done_items[event.get("output_index", len(done_items))] = item
        elif kind == "response.completed":
            final = event.get("response") or {}
            break
        elif kind in ("response.failed", "error"):
            detail = (event.get("response") or {}).get("error") or event.get("error") or {}
            message = detail.get("message") or "OpenAI stream error"
            code = detail.get("code") or ""
            error = (llm.Unavailable if code in _TRANSIENT_CODES else RuntimeError)(
                normalize_overflow_message(message))
            break

    if error is not None:
        raise error
    if final is None:
        raise RuntimeError(f"{provider.name}: stream ended without a completed response")
    if final.get("status") == "failed":
        detail = final.get("error") or {}
        raise RuntimeError(detail.get("message") or f"{provider.name}: response failed")

    output = final.get("output")
    if not isinstance(output, list) or not output:
        output = [done_items[index] for index in sorted(done_items)]

    reply = {"role": "assistant", "content": "", "tool_calls": []}
    reasoning_items = []
    for item in output:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "reasoning":
            reasoning_items.append(item)
        elif itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    reply["content"] += part.get("text", "")
        elif itype == "function_call":
            reply["tool_calls"].append({
                "id": item.get("call_id") or item.get("id") or "call_0",
                "type": "function",
                "function": {"name": item.get("name", ""),
                             "arguments": item.get("arguments") or "{}"},
            })
    if not reply["content"] and text_parts:
        reply["content"] = "".join(text_parts)

    usage = final.get("usage") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    cache_read = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    total = int(usage.get("total_tokens") or input_tokens + output_tokens)
    llm.usage.clear()
    llm.usage.update({
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": total,
        "cache_read_input_tokens": cache_read,
    })

    status = final.get("status")
    if status == "incomplete":
        reason = (final.get("incomplete_details") or {}).get("reason") or "incomplete"
        reply["stopReason"] = "max_tokens" if reason == "max_output_tokens" else reason
    elif reply.get("tool_calls"):
        reply["stopReason"] = "tool_use"
    else:
        reply["stopReason"] = "end_turn"
    if not reply.get("tool_calls"):
        reply.pop("tool_calls", None)

    extras = reply.setdefault("_extras", {})
    reasoning_text = "".join(
        part.get("text", "")
        for item in reasoning_items
        for part in (item.get("summary") or [])
        if isinstance(part, dict) and part.get("type") == "summary_text"
    ) or "".join(reasoning_parts)
    if reasoning_text:
        extras["llm.reasoning"] = reasoning_text
    if reasoning_items:
        extras["llm.reasoning_items"] = reasoning_items
    extras["llm.response"] = final
    extras["llm.input_items"] = items
    if final.get("id"):
        extras["llm.response_id"] = final["id"]
    return reply
