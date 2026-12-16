"""OpenAI-compatible tool/function calling formatting and parsing for Qwen4."""

from __future__ import annotations

import json
import re
import secrets

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>")

_TOOLS_HEADER = (
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)
_TOOLS_FOOTER = (
    "\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
)


def _format_tool_defs(tools: list[dict]) -> str:
    lines = [json.dumps(t, ensure_ascii=False) for t in tools]
    return _TOOLS_HEADER + "\n".join(lines) + _TOOLS_FOOTER


def extract_multimodal_parts(content) -> tuple[str, list[dict]]:
    """Normalize OpenAI content (str or multipart list) into text + extracted media parts.

    Image parts are replaced inline with `<|vision_start|><|image_pad|><|vision_end|>`
    placeholders (expanded to exact patch counts once the vision encoder runs).
    """
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return json.dumps(content, ensure_ascii=False), []
    pieces: list[str] = []
    media: list[dict] = []
    for item in content:
        if not isinstance(item, dict):
            pieces.append(str(item))
            continue
        ptype = item.get("type")
        if ptype == "text":
            pieces.append(str(item.get("text", "")))
        elif ptype == "image_url":
            img = item.get("image_url")
            url = img if isinstance(img, str) else (img.get("url", "") if isinstance(img, dict) else "")
            detail = img.get("detail", "auto") if isinstance(img, dict) else "auto"
            media.append({"type": "image", "url": url, "detail": detail})
            pieces.append("<|vision_start|><|image_pad|><|vision_end|>")
        elif ptype == "input_audio":
            aud = item.get("input_audio") or {}
            media.append({"type": "audio", "data": aud.get("data", ""), "format": aud.get("format", "wav")})
        else:
            pieces.append(json.dumps(item, ensure_ascii=False))
    return "".join(pieces), media


def prepare_messages_with_tools(
    messages: list[dict],
    tools: list[dict] | None = None,
    tool_choice=None,
    *,
    return_media: bool = False,
) -> list[dict] | tuple[list[dict], list[dict]]:
    """Normalize OpenAI messages (including tool roles, tool_calls, and multimodal parts) for Qwen4."""
    out: list[dict] = []
    all_media: list[dict] = []
    for msg in messages:
        role = msg.get("role", "user")
        content, media = extract_multimodal_parts(msg.get("content"))
        all_media.extend(media)

        if role == "tool":
            payload = f"<tool_response>\n{content}\n</tool_response>"
            out.append({"role": "user", "content": payload})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            parts = [content] if content else []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = raw_args
                else:
                    parsed_args = raw_args
                call_json = json.dumps(
                    {"name": fn.get("name", ""), "arguments": parsed_args},
                    ensure_ascii=False,
                )
                parts.append(f"<tool_call>\n{call_json}\n</tool_call>")
            out.append({"role": "assistant", "content": "\n".join(parts)})
            continue

        out.append({"role": role, "content": content})

    if tools and tool_choice != "none":
        block = _format_tool_defs(tools)
        if out and out[0].get("role") == "system":
            out[0] = {"role": "system", "content": out[0]["content"] + block}
        else:
            out.insert(0, {"role": "system", "content": "You are a helpful assistant." + block})
    return (out, all_media) if return_media else out


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Extract <tool_call>...</tool_call> JSON blocks into OpenAI tool_calls."""
    calls: list[dict] = []
    spans: list[tuple[int, int]] = []
    for match in TOOL_CALL_RE.finditer(text):
        raw = match.group(1)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            continue
        args = obj.get("arguments", {})
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        calls.append(
            {
                "id": "call_" + secrets.token_hex(6),
                "type": "function",
                "function": {
                    "name": obj["name"],
                    "arguments": args_str,
                },
            }
        )
        spans.append(match.span())

    if not calls:
        return text, []

    kept = []
    cursor = 0
    for start, end in spans:
        kept.append(text[cursor:start])
        cursor = end
    kept.append(text[cursor:])
    clean = "".join(kept).strip()
    return clean, calls
