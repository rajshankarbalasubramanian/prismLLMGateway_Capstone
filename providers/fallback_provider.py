import time
from typing import AsyncIterator


class FallbackProvider:
    """Reliable local/mock fallback provider implementing generate() and stream_generate()."""

    name = "mock-fallback"

    async def generate(self, messages: list[dict], model: str) -> dict:
        last_user_msg = next(
            (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        reply_text = f"[Fallback provider '{self.name}' response for model '{model}']: {last_user_msg[:200]}"
        prompt_tokens = max(1, len(" ".join(m.get("content", "") for m in messages)) // 4)
        completion_tokens = max(1, len(reply_text) // 4)

        return {
            "id": f"chatcmpl-fallback-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def stream_generate(self, messages: list[dict], model: str) -> AsyncIterator[str]:
        data = await self.generate(messages=messages, model=model)
        content = data["choices"][0]["message"]["content"]
        words = content.split(" ")
        created = data["created"]
        chunk_id = data["id"]

        for idx, word in enumerate(words):
            token_piece = word if idx == len(words) - 1 else f"{word} "
            payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": token_piece}, "finish_reason": None}],
            }
            yield f"data: {json_dumps(payload)}"

        final_chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": data["usage"],
        }
        yield f"data: {json_dumps(final_chunk)}"
        yield "data: [DONE]"


def json_dumps(obj: dict) -> str:
    import json
    return json.dumps(obj)