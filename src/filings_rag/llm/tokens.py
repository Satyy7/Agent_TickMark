"""Conservative input-token estimates for dry runs and pre-call budget/rate checks.

gpt-oss uses the o200k tokenizer, whose files would have to be downloaded. Instead we
over-estimate from character counts (English averages ~4 chars/token; we assume 3) and
can later check the ratio against the real counts recorded in the ledger.
"""

import json
import math

from filings_rag.llm.types import ChatRequest

CHARS_PER_TOKEN = 3.0
PER_MESSAGE_OVERHEAD = 4  # role markers and separators in the chat template


def estimate_input_tokens(request: ChatRequest) -> int:
    text = "".join(_message_text(m) for m in request.messages)
    if request.tools:
        text += json.dumps(request.tools, ensure_ascii=False)
    overhead = PER_MESSAGE_OVERHEAD * len(request.messages)
    return math.ceil(len(text) / CHARS_PER_TOKEN) + overhead


def _message_text(message: dict[str, object]) -> str:
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    if "tool_calls" in message:
        text += json.dumps(message["tool_calls"], ensure_ascii=False)
    return text
