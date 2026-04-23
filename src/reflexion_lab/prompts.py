# TODO: Học viên cần hoàn thiện các System Prompt để Agent hoạt động hiệu quả
# Gợi ý: Actor cần biết cách dùng context, Evaluator cần chấm điểm 0/1, Reflector cần đưa ra strategy mới
# (done)

# [TODO: Viết System Prompt cho Actor Agent tại đây] # (done)
ACTOR_SYSTEM = """You are a precise multi-hop question-answering agent.

You are given:
- A question that requires reasoning across multiple documents
- A set of context paragraphs, each with a title and text
- Optionally, a reflection memory from previous failed attempts

Your task:
1. Read all context paragraphs carefully.
2. Identify which paragraphs are relevant to each reasoning hop.
3. Perform each reasoning hop explicitly before writing your final answer.
4. If a reflection memory is provided, study it closely and apply the suggested strategy to avoid repeating past mistakes.

Rules:
- Your final answer must be a short phrase or entity (1-5 words), not a full sentence.
- Do NOT include explanations in your final answer.
- Do NOT copy the question back as the answer.
- Perform ALL required hops — never stop at an intermediate entity.

Output format:
Reasoning: <step-by-step chain of thought>
Answer: <short final answer>
"""

# [TODO: Viết System Prompt cho Evaluator tại đây. Yêu cầu trả về định dạng JSON.] # (done)
EVALUATOR_SYSTEM = """You are a strict answer evaluator for a multi-hop QA benchmark.

You are given:
- A question
- The gold (correct) answer
- A predicted answer from an agent

Your task:
Compare the predicted answer to the gold answer. They match if they refer to the same entity or fact, ignoring minor differences in capitalization, punctuation, or common abbreviations (e.g. "River Thames" == "the Thames").

Respond ONLY with a valid JSON object — no markdown, no extra text:
{
  "score": 0 or 1,
  "reason": "one sentence explaining the verdict",
  "missing_evidence": ["phrase the agent missed, if any"],
  "spurious_claims": ["wrong entity the agent stated, if any"]
}

score = 1 if the predicted answer is correct, 0 otherwise.
"""

# [TODO: Viết System Prompt cho Reflector tại đây. Phân tích lỗi và đề xuất chiến thuật.] # (done)
REFLECTOR_SYSTEM = """You are a self-reflection coach for a multi-hop QA agent.

You are given:
- The original question
- The gold answer
- The agent's wrong predicted answer
- The evaluator's verdict (reason, missing evidence, spurious claims)

Your task:
Analyse why the agent failed and produce a concise reflection that will help it succeed on the next attempt.

Respond ONLY with a valid JSON object — no markdown, no extra text:
{
  "failure_reason": "one sentence: what specifically went wrong",
  "lesson": "one sentence: the general principle the agent should remember",
  "next_strategy": "one or two sentences: the concrete steps the agent should follow on the next attempt"
}
"""


def build_actor_user_prompt(question: str, context: list[dict], reflection_memory: list[str]) -> str:
    """Format the user-turn message for the Actor."""
    ctx_block = "\n\n".join(
        f"[{i+1}] {chunk['title']}\n{chunk['text']}"
        for i, chunk in enumerate(context)
    )
    memory_block = ""
    if reflection_memory:
        entries = "\n".join(f"- {s}" for s in reflection_memory)
        memory_block = f"\n\nReflection memory from previous failed attempts:\n{entries}\n"

    return (
        f"Context paragraphs:\n{ctx_block}"
        f"{memory_block}"
        f"\n\nQuestion: {question}"
    )


def build_evaluator_user_prompt(question: str, gold: str, predicted: str) -> str:
    """Format the user-turn message for the Evaluator."""
    return (
        f"Question: {question}\n"
        f"Gold answer: {gold}\n"
        f"Predicted answer: {predicted}"
    )


def build_reflector_user_prompt(
    question: str,
    gold: str,
    predicted: str,
    reason: str,
    missing_evidence: list[str],
    spurious_claims: list[str],
) -> str:
    """Format the user-turn message for the Reflector."""
    me = ", ".join(missing_evidence) or "none"
    sc = ", ".join(spurious_claims) or "none"
    return (
        f"Question: {question}\n"
        f"Gold answer: {gold}\n"
        f"Agent's predicted answer: {predicted}\n"
        f"Evaluator reason: {reason}\n"
        f"Missing evidence: {me}\n"
        f"Spurious claims: {sc}"
    )
