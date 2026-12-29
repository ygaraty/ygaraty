"""Bounded OpenAI-compatible request (text + multimodal) and event translation."""

import asyncio
import json
import uuid

from fastapi import HTTPException
from ygaraty.backend_contracts.chat import (
    MAX_CHAT_BODY_BYTES,
    MAX_MULTIMODAL_BODY_BYTES,
    AudioPart,
    ChatRequest,
    EventKind,
    ImagePart,
    Message,
    Role,
    TextPart,
)
from ygaraty.backend_contracts.models import HistoryMode

from ygaraty.backends.webgpu.configuration import json_object


def parse_message_content(raw_content):
    """Parse OpenAI message content: either plain str or multipart list."""
    if isinstance(raw_content, str):
        return raw_content
    if not isinstance(raw_content, list) or not raw_content:
        raise ValueError("Expected string or non-empty content parts list")
    parts = []
    for item in raw_content:
        if not isinstance(item, dict) or "type" not in item:
            raise ValueError("Invalid content part")
        ptype = item["type"]
        if ptype == "text":
            if not isinstance(item.get("text"), str):
                raise ValueError("Text part requires string text")
            parts.append(TextPart(item["text"]))
        elif ptype == "image_url":
            img = item.get("image_url")
            if isinstance(img, str):
                parts.append(ImagePart(img))
            elif isinstance(img, dict) and isinstance(img.get("url"), str):
                detail = img.get("detail", "auto")
                parts.append(ImagePart(img["url"], detail=detail))
            else:
                raise ValueError("image_url part requires url")
        elif ptype == "input_audio":
            aud = item.get("input_audio")
            if not isinstance(aud, dict) or not isinstance(aud.get("data"), str):
                raise ValueError("input_audio part requires data")
            fmt = aud.get("format", "wav")
            parts.append(AudioPart(aud["data"], format=fmt))
        else:
            raise ValueError(f"Unsupported content part type: {ptype!r}")
    return tuple(parts)


async def read_chat(request, model_id, *, allow_multimodal=False):
    max_bytes = MAX_MULTIMODAL_BODY_BYTES if allow_multimodal else MAX_CHAT_BODY_BYTES
    body = bytearray()
    try:
        async with asyncio.timeout(30):
            async for part in request.stream():
                body.extend(part)
                if len(body) > max_bytes:
                    limit_mib = max_bytes >> 20
                    raise HTTPException(413, f"Request exceeds {limit_mib} MiB")
    except TimeoutError:
        raise HTTPException(408, "Body deadline exceeded") from None
    try:
        data = json_object(bytes(body))
        if set(data) - {
            "model",
            "messages",
            "stream",
            "max_tokens",
            "conversation_id",
            "temperature",
            "n",
        }:
            raise ValueError("Unsupported request field")
        if type(data.get("stream", False)) is not bool:
            raise ValueError("stream must be boolean")
        if type(data.get("n", 1)) is not int or data.get("n", 1) != 1:
            raise ValueError("Only n=1 is supported")
        temperature = data.get("temperature", 0)
        if type(temperature) not in (int, float) or temperature != 0:
            raise ValueError("Only temperature=0 is supported")
        raw = data["messages"]
        if not isinstance(raw, list) or any(
            not isinstance(m, dict) or set(m) != {"role", "content"}
            for m in raw
        ):
            raise ValueError("Expected messages with role and content")
        messages = tuple(
            Message(Role(m["role"]), parse_message_content(m["content"]))
            for m in raw
        )
        if not allow_multimodal and any(m.has_media() for m in messages):
            raise ValueError("Multimodal inputs are not enabled on this endpoint")
        value = ChatRequest(
            uuid.uuid4().hex,
            data.get("conversation_id", uuid.uuid4().hex),
            data.get("model", model_id),
            HistoryMode.FULL,
            messages,
            data.get("max_tokens"),
        )
    except (ValueError, TypeError, KeyError):
        raise HTTPException(
            400, "Invalid or unsupported chat request"
        ) from None
    return value, data.get("stream", False)


def error_status(code):
    return {
        "access_revoked": 403,
        "stale_epoch": 409,
        "conversation_busy": 409,
        "overloaded": 429,
        "not_ready": 503,
        "execution_failed": 503,
    }.get(code, 400)


async def sse(handle, model):
    # Keep HTTP readers connected during long prefills. SSE comments carry no
    # generated text and do not extend the backend's progress deadline.
    events = handle.events().__aiter__()
    pending = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(anext(events))
            done, _ = await asyncio.wait({pending}, timeout=30)
            if not done:
                yield ": keep-alive\n\n"
                continue
            try:
                event = pending.result()
            except StopAsyncIteration:
                break
            finally:
                pending = None
            value = dict(
                id=handle.request_id,
                object="chat.completion.chunk",
                model=model,
            )
            if event.kind == EventKind.ACCEPTED:
                value["choices"] = [
                    dict(
                        index=0,
                        delta={"role": "assistant"},
                        finish_reason=None,
                    )
                ]
            elif event.kind == EventKind.TEXT:
                value["choices"] = [
                    dict(
                        index=0,
                        delta={"content": event.text},
                        finish_reason=None,
                    )
                ]
            elif event.kind == EventKind.COMPLETED:
                value["choices"] = [
                    dict(
                        index=0,
                        delta={},
                        finish_reason=event.finish_reason.value,
                    )
                ]
                value["usage"] = usage(event.usage)
                value["metrics"] = getattr(handle, "metrics", None)
            else:
                value = {
                    "error": {
                        "code": event.failure.code.value
                        if event.failure
                        else "cancelled",
                        "message": event.failure.message
                        if event.failure
                        else "Request cancelled",
                    }
                }
            yield "data: " + json.dumps(value) + "\n\n"
        yield "data: [DONE]\n\n"
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await asyncio.shield(handle.aclose())


def usage(value):
    return dict(
        prompt_tokens=value.prompt_tokens,
        completion_tokens=value.output_tokens,
        total_tokens=value.prompt_tokens + value.output_tokens,
    )


async def completion(handle, model):
    text = []
    characters = 0
    try:
        async for event in handle.events():
            if event.kind == EventKind.TEXT:
                text.append(event.text)
                characters += len(event.text)
                if characters > 4 << 20:
                    raise HTTPException(
                        413, "Response exceeds 4 MiB; use streaming"
                    )
            elif event.kind == EventKind.COMPLETED:
                return dict(
                    id=handle.request_id,
                    object="chat.completion",
                    model=model,
                    choices=[
                        dict(
                            index=0,
                            message=dict(
                                role="assistant", content="".join(text)
                            ),
                            finish_reason=event.finish_reason.value,
                        )
                    ],
                    usage=usage(event.usage),
                    metrics=getattr(handle, "metrics", None),
                )
            elif event.kind in (EventKind.FAILED, EventKind.CANCELLED):
                raise HTTPException(
                    503,
                    event.failure.message
                    if event.failure
                    else "Request cancelled",
                )
    finally:
        await asyncio.shield(handle.aclose())
    raise HTTPException(503, "Incomplete response")
