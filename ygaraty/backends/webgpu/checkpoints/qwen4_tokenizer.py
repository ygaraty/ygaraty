"""Qwen4 text chat encoding from the GGUF vocabulary, without remote code.

Implements the text-only system/user/assistant subset of the pinned official
encoder. User content is always ordinary text, even when it spells a protocol
delimiter. Images, tools, structured content and MTP are not supported.
"""

PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class TextTokenizer:
    @classmethod
    def from_gguf(cls, first_shard):
        from .gguf_remote import read_header

        return cls(read_header(first_shard, include_tokenizer=True))

    def __init__(self, header):
        import tiktoken

        if header.architecture() != "qwen4exp":
            raise ValueError("Expected a Qwen4 GGUF vocabulary")
        metadata = header.metadata
        if metadata.get("tokenizer.ggml.pre") != "qwen4":
            raise ValueError("Expected the Qwen4 tiktoken pre-tokenizer")
        tokens = metadata["tokenizer.ggml.tokens"]
        if len(tokens) != 248320:
            raise ValueError("Unexpected Qwen4 vocabulary size")
        # Reverse GPT-2's reversible byte-to-Unicode alphabet stored in GGUF.
        visible = (
            list(range(33, 127))
            + list(range(161, 173))
            + list(range(174, 256))
        )
        alphabet = {chr(b): b for b in visible}
        for i, b in enumerate(b for b in range(256) if b not in visible):
            alphabet[chr(256 + i)] = b
        ranks = {
            bytes(alphabet[ch] for ch in token): i
            for i, token in enumerate(tokens[:248044])
        }
        if len(ranks) != 248044:
            raise ValueError("Duplicate base vocabulary entries")
        self.special = {
            token: i for i, token in enumerate(tokens) if i >= 248044
        }
        self.encoding = tiktoken.Encoding(
            name="ygaraty-qwen4-text",
            pat_str=PATTERN,
            mergeable_ranks=ranks,
            special_tokens=self.special,
        )

    def ordinary(self, text):
        if not isinstance(text, str):
            raise ValueError("Qwen4 supports plain text strings only")
        return self.encoding.encode_ordinary(text)

    def chat(self, messages, *, reasoning_effort="off"):
        if reasoning_effort not in {"off", "low", "high", "xhigh"}:
            raise ValueError("Unsupported reasoning effort")
        messages = [
            {
                "role": "system",
                "content": f"Reasoning effort is set to {reasoning_effort}.",
            },
            *messages,
        ]
        result = []
        for message in messages:
            if not isinstance(message, dict) or set(message) - {
                "role",
                "content",
                "reasoning_content",
            }:
                raise ValueError(
                    "Only text messages without tools are supported"
                )
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(
                content, str
            ):
                raise ValueError("Unsupported text message")
            result += [self.special["<|im_start|>"]]
            result += self.ordinary(role + "\n")
            if role == "assistant":
                reasoning = message.get("reasoning_content", "")
                if not isinstance(reasoning, str):
                    raise ValueError("Reasoning must be plain text")
                result += [self.special["<think>"]]
                result += self.ordinary(reasoning.strip())
                result += [self.special["</think>"]]
                content = content.strip()
            result += self.ordinary(content)
            result += [self.special["<|im_end|>"]]
            result += self.ordinary("\n")
        result += [self.special["<|im_start|>"]]
        result += self.ordinary("assistant\n")
        result += [self.special["<think>"]]
        if reasoning_effort == "off":
            result += [self.special["</think>"]]
        return result

    def token_bytes(self, token):
        return self.encoding.decode_single_token_bytes(token)

    def decode(self, ids):
        return self.encoding.decode(ids)
