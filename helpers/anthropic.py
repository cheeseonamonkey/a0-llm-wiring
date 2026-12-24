"""Anthropic Messages transport for A0Lite: the wire protocol only.

Pure, provider-agnostic, host-agnostic: no A0Lite imports at module
level, no provider identities, no UI. A provider plugin builds on this
by registering a preset with ``api: "anthropic-messages"`` and shaping
``provider.body`` (see ``plugin/README.md`` for the contract).

The transport mirrors the host's native OpenAI transport semantics:

- ``chat_completions(provider, model, messages, on_text, tools)`` is
  the APIS entry shape: async, streams text through ``on_text``,
  returns the assistant message dict with ``tool_calls`` when the
  model called tools;
- usage is published into ``llm.usage`` with the standard keys
  (``prompt_tokens`` / ``completion_tokens`` / ``total_tokens``) so
  the host's token counting and compaction keep working;
- reasoning text (``thinking`` blocks) is collected into
  ``_extras["llm.reasoning"]`` like the native transport, and the
  thinking blocks themselves — text plus ``signature``, or a
  ``redacted_thinking`` block's data — are carried in
  ``_extras["llm.thinking_blocks"]`` so a later turn passes them back
  to the API unchanged, as Anthropic requires;
- the provider's extra ``headers`` (e.g. ``anthropic-beta`` flags) are
  sent with every request, values ``$ENV``-resolved like the host's
  own fetch; the credential header always wins;
- transient HTTP failures raise the host's ``Unavailable`` so the
  native patient retry applies; permanent failures raise
  ``RuntimeError``; body size is bounded, redirects are rejected, and
  the credential is redacted from error text.

Extension stages: the entry accepts ``stages={...}`` mapping a stage
function's own name to a replacement with the same signature —
``convert_messages``, ``build_payload``, ``sanitize_tinker_payload``.
That is the whole override surface: one key per stage, no renaming.
Provider plugins normally register through ``helpers.registration``
instead of calling the entry directly.
"""
import asyncio
import json
import threading
import urllib.error
import urllib.request

MAX_BODY = 8 * 1024 * 1024
ANTHROPIC_VERSION = "2023-06-01"

# Host thinking levels -> Tinker/Anthropic effort values.
THINKING_LEVEL_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content
                       if isinstance(part, dict) and part.get("type") == "text")
    return ""


def _user_blocks(content):
    """A0Lite user content (str or parts) -> Anthropic content blocks."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and part.get("text"):
            blocks.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image":
            if part.get("url"):
                blocks.append({"type": "image", "source": {
                    "type": "url", "url": part["url"]}})
            else:
                blocks.append({"type": "image", "source": {
                    "type": "base64",
                    "media_type": part.get("mimeType", "image/png"),
                    "data": part.get("data", ""),
                }})
    return blocks


def _assistant_blocks(message):
    """A0Lite assistant message -> Anthropic blocks (thinking, text, tools).

    Structured thinking blocks carried in ``_extras`` (text + signature,
    or redacted data) are replayed first, byte-identical, in their
    original position ahead of text and tool calls — the API rebuilds
    the original thinking from the signature, so they must go back
    unchanged. A bare ``llm.reasoning`` string (older replies, other
    transports) still replays as one unsigned thinking block, the
    historical behavior.
    """
    blocks = []
    extras = message.get("_extras") or {}
    structured = extras.get("llm.thinking_blocks")
    text = _text_of(message.get("content"))
    if isinstance(structured, list) and structured:
        for block in structured:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "thinking":
                blocks.append({"type": "thinking",
                               "thinking": block.get("thinking", ""),
                               "signature": block.get("signature", "")})
            elif block.get("type") == "redacted_thinking":
                blocks.append({"type": "redacted_thinking",
                               "data": block.get("data", "")})
        if text:
            blocks.append({"type": "text", "text": text})
    else:
        if text:
            blocks.append({"type": "text", "text": text})
        reasoning = extras.get("llm.reasoning")
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning, "signature": ""})
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args else {}
            except ValueError:
                args = {}
        blocks.append({
            "type": "tool_use",
            "id": call.get("id") or "call_0",
            "name": fn.get("name", ""),
            "input": args if isinstance(args, dict) else {},
        })
    return blocks


def convert_messages(messages):
    """A0Lite chat messages -> (system prompt, Anthropic messages)."""
    system = []
    out = []
    for message in messages or ():
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system":
            system.append(_text_of(message.get("content")))
        elif role == "user":
            blocks = _user_blocks(message.get("content"))
            if blocks:
                out.append({"role": "user", "content": blocks})
        elif role == "assistant":
            blocks = _assistant_blocks(message)
            if blocks:
                out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id", ""),
                "content": _user_blocks(message.get("content"))
                if isinstance(message.get("content"), list)
                else _text_of(message.get("content")),
            }
            if message.get("isError") or message.get("is_error"):
                result["is_error"] = True
            last = out[-1] if out else None
            if last and last.get("role") == "user" \
                    and isinstance(last.get("content"), list) \
                    and all(b.get("type") == "tool_result" for b in last["content"]):
                last["content"].append(result)
            else:
                out.append({"role": "user", "content": [result]})
    return "\n\n".join(text for text in system if text).strip() or None, out


def build_payload(provider, model, system, messages, tools, reasoning_level):
    """Assemble the Anthropic request body from host state."""
    body = getattr(provider, "body", {}) or {}
    config = body.get("anthropic") or {} if isinstance(body.get("anthropic"), dict) else {}
    context = config.get("context_window") or 65536
    max_tokens = config.get("max_tokens") or min(32768, int(context) // 2)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if system:
        payload["system"] = system
    if tools:
        payload["tools"] = [
            {"name": t.get("name", ""), "description": t.get("description", ""),
             "input_schema": t.get("parameters") or {"type": "object", "properties": {}}}
            for t in tools if isinstance(t, dict) and t.get("name")
        ]
    temp = body.get("temperature")
    if temp is not None:
        payload["temperature"] = temp
    metadata = body.get("metadata")
    if isinstance(metadata, dict):
        payload["metadata"] = metadata
    if reasoning_level is not None:
        if reasoning_level == "off":
            payload["thinking"] = {"type": "disabled"}
        else:
            effort = THINKING_LEVEL_MAP.get(reasoning_level, reasoning_level)
            payload["thinking"] = {"type": "adaptive"}
            payload["output_config"] = {"effort": effort}
    return payload


def sanitize_tinker_payload(payload):
    """Strip adaptive thinking blocks, keeping output_config (Tinker quirk)."""
    if not isinstance(payload, dict):
        return payload
    thinking = payload.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "adaptive":
        rest = dict(payload)
        rest.pop("thinking", None)
        return rest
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
        message = f"Anthropic HTTP {error.code}"
        if detail:
            try:
                message += ": " + (json.loads(detail).get("error") or {}).get("message", detail)
            except ValueError:
                message += ": " + detail
        message = _redact(message, headers.get("x-api-key") or "")
        kind = llm.Unavailable if error.code in (408, 429) or error.code >= 500 else RuntimeError
        raise kind(message) from None
    except (urllib.error.URLError, OSError) as error:
        raise llm.Unavailable(_redact(f"request failed for {url}: {error}", headers.get("x-api-key") or "")) from None


async def anthropic_chat_completions(provider, model, messages, on_text, tools, *, converter=None, payload_builder=None, sanitizer=None):
    """APIS entry: stream one Anthropic Messages completion.

    ``provider`` carries url/key/body/headers; ``provider.body["anthropic"]``
    may tune the request per model (see plugin/README.md). Conversion,
    payload building and provider-specific sanitation are
    ``@extensible`` named A0Lite hooks for provider plugins.
    """
    from core import config
    from extensions import llm

    key = config.resolve(provider.key) or None
    if not key:
        raise RuntimeError(f"{provider.name}: API key required; set the provider key")

    system, converted = (converter or convert_messages)(messages)
    reasoning_level = None
    field = "reasoning_effort"
    try:
        field = config.load().get("providers", {}).get(provider.name, {}).get("reasoning", {}).get("field", field)
    except Exception:
        pass
    body = getattr(provider, "body", {}) or {}
    for part in str(field).split("/"):
        if not isinstance(body, dict):
            break
        reasoning_level = body.get(part)
        body = body.get(part) if isinstance(body.get(part), dict) else None
    payload = (sanitizer or sanitize_tinker_payload)(
        (payload_builder or build_payload)(provider, model, system, converted, tools, reasoning_level))

    url = provider.url.rstrip("/") + "/v1/messages"
    # The provider's extra headers ride every request, values resolved
    # like the host's own fetch resolves them; the wiring's required
    # headers are set after, so a stray provider header cannot shadow
    # the credential, and anthropic-version only defaults.
    headers = {name: config.resolve(value)
               for name, value in (getattr(provider, "headers", None) or {}).items()}
    headers["Content-Type"] = "application/json"
    headers["x-api-key"] = key
    if not any(name.lower() == "anthropic-version" for name in headers):
        headers["anthropic-version"] = ANTHROPIC_VERSION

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

    reply = {"role": "assistant", "content": "", "tool_calls": []}
    blocks = {}
    usage = {}
    thinking_blocks = []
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
        if kind == "message_start":
            usage = (event.get("message") or {}).get("usage") or {}
        elif kind == "content_block_start":
            idx = event.get("index", 0)
            block = event.get("content_block") or {}
            btype = block.get("type")
            index = len(reply["content"])
            if btype == "text":
                reply["content"] += ""
                blocks[idx] = {"index": index, "kind": "text"}
            elif btype == "thinking":
                wire = {"type": "thinking",
                        "thinking": block.get("thinking", ""),
                        "signature": block.get("signature", "")}
                blocks[idx] = {"index": index, "kind": "thinking", "wire": wire}
                thinking_blocks.append(wire)
            elif btype == "redacted_thinking":
                wire = {"type": "redacted_thinking", "data": block.get("data", "")}
                blocks[idx] = {"index": index, "kind": "redacted"}
                thinking_blocks.append(wire)
            elif btype == "tool_use":
                blocks[idx] = {"index": index, "kind": "tool", "id": block.get("id", ""), "name": block.get("name", ""), "text": ""}
                reply["content"] += ""
        elif kind == "content_block_delta":
            pos = blocks.get(event.get("index", 0))
            if pos is None:
                continue
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta" and delta.get("text"):
                reply["content"] += delta["text"]
                on_text(delta["text"])
            elif dtype == "thinking_delta" and delta.get("thinking") and pos["kind"] == "thinking":
                pos["wire"]["thinking"] += delta["thinking"]
            elif dtype == "signature_delta" and pos["kind"] == "thinking":
                pos["wire"]["signature"] += delta.get("signature") or ""
            elif dtype == "input_json_delta" and pos["kind"] == "tool" and delta.get("partial_json"):
                pos["text"] += delta["partial_json"]
        elif kind == "content_block_stop":
            pos = blocks.get(event.get("index", 0))
            if pos is None:
                continue
            if pos["kind"] == "tool":
                try:
                    arguments = json.loads(pos["text"] or "{}")
                except ValueError:
                    arguments = {}
                reply["tool_calls"].append({
                    "id": pos["id"], "type": "function",
                    "function": {"name": pos["name"], "arguments": json.dumps(arguments, ensure_ascii=False)},
                })
            blocks.pop(event.get("index", 0), None)
        elif kind == "message_delta":
            usage = event.get("usage") or usage
            if (event.get("delta") or {}).get("stop_reason"):
                reply["stopReason"] = event["delta"]["stop_reason"]
        elif kind == "error":
            error = RuntimeError((event.get("error") or {}).get("message", "Anthropic stream error"))
            break

    if error is not None:
        raise error
    if not reply.get("content") and not reply.get("tool_calls") and not thinking_blocks:
        raise RuntimeError(f"{provider.name}: stream ended without a response")

    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_write = int(usage.get("cache_creation_input_tokens") or 0)
    total = input_tokens + output_tokens + cache_read + cache_write
    llm.usage.clear()
    llm.usage.update({
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": total,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
    })

    if reply.get("stopReason") == "tool_use" and not reply.get("tool_calls"):
        reply["stopReason"] = None
    if not reply.get("tool_calls"):
        reply.pop("tool_calls", None)
    if thinking_blocks:
        extras = reply.setdefault("_extras", {})
        reasoning = "".join(b.get("thinking", "") for b in thinking_blocks
                            if b.get("type") == "thinking")
        if reasoning:
            extras["llm.reasoning"] = reasoning
        extras["llm.thinking_blocks"] = thinking_blocks
    return reply
