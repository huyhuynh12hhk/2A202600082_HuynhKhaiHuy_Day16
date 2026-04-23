"""
Real LLM runtime for the Reflexion lab — replaces mock_runtime.py.

Uses the OllamaChatbot from src/oagent/chatbot.py (reuses its HTTP client,
connection error handling, and streaming logic without duplication).

Switch between mock and real via the USE_MOCK env variable:
    USE_MOCK=1 python run_benchmark.py   # use mock data
    python run_benchmark.py              # use real Ollama
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict

from src.oagent.chatbot import ChatMessage, OllamaChatbot, OllamaError
from .prompts import (
    ACTOR_SYSTEM,
    EVALUATOR_SYSTEM,
    REFLECTOR_SYSTEM,
    build_actor_user_prompt,
    build_evaluator_user_prompt,
    build_reflector_user_prompt,
)
from .schemas import JudgeResult, QAExample, ReflectionEntry
from .utils import normalize_answer

# ---------------------------------------------------------------------------
# Shared client — reads OLLAMA_MODEL and OLLAMA_URL from env with fallbacks
# ---------------------------------------------------------------------------
# _MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b-instruct-q6_K")
_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b-instruct-q5_K_M")
_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "30000"))  # 5 min — covers cold model load

FAILURE_MODE_BY_QID: dict[str, str] = {}  # populated at runtime from wrong answers


def _client() -> OllamaChatbot:
    return OllamaChatbot(model=_MODEL, base_url=_BASE_URL, timeout=_TIMEOUT)


# ---------------------------------------------------------------------------
# Internal helper: call /api/chat and return (text, total_tokens, latency_ms)
# ---------------------------------------------------------------------------
def _chat_with_meta(
    system: str,
    user: str,
    temperature: float = 0.0,
) -> tuple[str, int, int]:
    """
    Call Ollama chat endpoint and return (reply_text, total_tokens, latency_ms).
    total_tokens = prompt_eval_count + eval_count from the Ollama response.
    """
    bot = _client()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    payload: dict = {
        "model": _MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }

    t0 = time.perf_counter()
    # Reuse OllamaChatbot's _request_json to get the full response dict
    resp = bot._request_json("POST", "/api/chat", payload)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    content = resp.get("message", {}).get("content", "")
    if not isinstance(content, str):
        raise OllamaError("Ollama response missing assistant content.")

    prompt_tokens = resp.get("prompt_eval_count", 0)
    output_tokens = resp.get("eval_count", 0)
    total_tokens = prompt_tokens + output_tokens

    return content.strip(), total_tokens, latency_ms


# ---------------------------------------------------------------------------
# Public API — same signatures as mock_runtime so agents.py needs no changes
# beyond swapping the import
# ---------------------------------------------------------------------------

def actor_answer(
    example: QAExample,
    attempt_id: int,
    agent_type: str,
    reflection_memory: list[str],
) -> tuple[str, int, int]:
    """
    Call the Actor LLM and return (answer_text, total_tokens, latency_ms).

    The Actor prompt includes all context paragraphs and any accumulated
    reflection strategies from prior failed attempts.
    """
    user_msg = build_actor_user_prompt(
        question=example.question,
        context=[c.model_dump() for c in example.context],
        reflection_memory=reflection_memory,
    )
    raw, tokens, latency = _chat_with_meta(ACTOR_SYSTEM, user_msg, temperature=0.0)

    # Extract the line starting with "Answer:" — fall back to full response
    for line in raw.splitlines():
        if line.lower().startswith("answer:"):
            return line.split(":", 1)[1].strip(), tokens, latency
    return raw, tokens, latency


def evaluator(example: QAExample, answer: str) -> tuple[JudgeResult, int, int]:
    """
    Call the Evaluator LLM and return (JudgeResult, total_tokens, latency_ms).

    Falls back to exact-match normalization if JSON parsing fails.
    """
    # Fast path: exact match via normalization avoids an extra LLM call
    if normalize_answer(example.gold_answer) == normalize_answer(answer):
        return (
            JudgeResult(score=1, reason="Exact match after normalization."),
            0,
            0,
        )

    user_msg = build_evaluator_user_prompt(
        question=example.question,
        gold=example.gold_answer,
        predicted=answer,
    )
    raw, tokens, latency = _chat_with_meta(EVALUATOR_SYSTEM, user_msg, temperature=0.0)

    try:
        data = json.loads(raw)
        return (
            JudgeResult(
                score=int(data.get("score", 0)),
                reason=data.get("reason", ""),
                missing_evidence=data.get("missing_evidence", []),
                spurious_claims=data.get("spurious_claims", []),
            ),
            tokens,
            latency,
        )
    except (json.JSONDecodeError, KeyError, ValueError):
        # Fallback: if LLM didn't return valid JSON, mark as incorrect
        return (
            JudgeResult(score=0, reason=f"Evaluator parse error. Raw: {raw[:120]}"),
            tokens,
            latency,
        )


def reflector(
    example: QAExample, attempt_id: int, judge: JudgeResult
) -> tuple[ReflectionEntry, int, int]:
    """
    Call the Reflector LLM and return (ReflectionEntry, total_tokens, latency_ms).
    """
    user_msg = build_reflector_user_prompt(
        question=example.question,
        gold=example.gold_answer,
        predicted="",  # agent already stored the wrong answer in judge context
        reason=judge.reason,
        missing_evidence=judge.missing_evidence,
        spurious_claims=judge.spurious_claims,
    )
    raw, tokens, latency = _chat_with_meta(REFLECTOR_SYSTEM, user_msg, temperature=0.0)

    try:
        data = json.loads(raw)
        return (
            ReflectionEntry(
                attempt_id=attempt_id,
                failure_reason=data.get("failure_reason", judge.reason),
                lesson=data.get("lesson", ""),
                next_strategy=data.get("next_strategy", ""),
            ),
            tokens,
            latency,
        )
    except (json.JSONDecodeError, KeyError):
        return (
            ReflectionEntry(
                attempt_id=attempt_id,
                failure_reason=judge.reason,
                lesson="Parse error — check Reflector prompt output format.",
                next_strategy="Re-read all context paragraphs and perform each hop explicitly.",
            ),
            tokens,
            latency,
        )
