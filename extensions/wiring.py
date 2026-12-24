"""Extensible transport entrypoints for provider plugins."""
from core.extensions import extensible
from extensions import llm
from ..helpers import anthropic, chat_completions, openai_responses
from . import providers as _providers  # noqa: F401


@extensible
def responses_input(messages):
    return openai_responses.convert_input(messages)


@extensible
def responses_payload(provider, model, instructions, items, tools, reasoning_level):
    return openai_responses.build_payload(provider, model, instructions, items, tools, reasoning_level)


@extensible
async def responses(provider, model, messages, on_text, tools):
    return await openai_responses.openai_responses(
        provider, model, messages, on_text, tools,
        converter=responses_input, payload_builder=responses_payload)


@extensible
def messages_input(messages):
    return anthropic.convert_messages(messages)


@extensible
def messages_payload(provider, model, system, messages, tools, reasoning_level):
    return anthropic.build_payload(provider, model, system, messages, tools, reasoning_level)


@extensible
def messages_sanitize(payload):
    return anthropic.sanitize_tinker_payload(payload)


@extensible
async def messages(provider, model, messages, on_text, tools):
    return await anthropic.anthropic_chat_completions(
        provider, model, messages, on_text, tools,
        converter=messages_input, payload_builder=messages_payload,
        sanitizer=messages_sanitize)


@extensible
def chat_input(messages):
    return chat_completions.convert_messages(messages)


@extensible
def chat_payload(provider, model, messages, tools):
    return chat_completions.build_payload(provider, model, messages, tools)


@extensible
async def chat(provider, model, messages, on_text, tools):
    return await chat_completions.chat_completions(
        provider, model, messages, on_text, tools,
        converter=chat_input, payload_builder=chat_payload)


llm.APIS["openai-responses"] = responses
llm.APIS["openai-chat"] = chat
llm.APIS["anthropic-messages"] = messages
