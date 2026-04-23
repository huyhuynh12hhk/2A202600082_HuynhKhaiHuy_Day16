from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

# Switch between real LLM and mock via env var (USE_MOCK=1 for mock)
if os.getenv("USE_MOCK", "0") == "1":
    from .mock_runtime import FAILURE_MODE_BY_QID, actor_answer as _mock_actor, evaluator as _mock_eval, reflector as _mock_reflector  # noqa: E501

    def actor_answer(example, attempt_id, agent_type, reflection_memory):
        return _mock_actor(example, attempt_id, agent_type, reflection_memory), 0, 0

    def evaluator(example, answer):
        return _mock_eval(example, answer), 0, 0

    def reflector(example, attempt_id, judge):
        return _mock_reflector(example, attempt_id, judge), 0, 0

else:
    from .llm_runtime import FAILURE_MODE_BY_QID, actor_answer, evaluator, reflector  # type: ignore[assignment]

from .schemas import AttemptTrace, QAExample, ReflectionEntry, RunRecord


@dataclass
class BaseAgent:
    agent_type: Literal["react", "reflexion"]
    max_attempts: int = 1

    def run(self, example: QAExample) -> RunRecord:
        reflection_memory: list[str] = []
        reflections: list[ReflectionEntry] = []
        traces: list[AttemptTrace] = []
        final_answer = ""
        final_score = 0

        for attempt_id in range(1, self.max_attempts + 1):
            answer, actor_tokens, actor_latency = actor_answer(
                example, attempt_id, self.agent_type, reflection_memory
            )
            judge, eval_tokens, eval_latency = evaluator(example, answer)

            # TODO: Replace with actual token count from LLM response # (done)
            token_estimate = actor_tokens + eval_tokens

            # TODO: Replace with actual latency measurement # (done)
            latency_ms = actor_latency + eval_latency

            trace = AttemptTrace(
                attempt_id=attempt_id,
                answer=answer,
                score=judge.score,
                reason=judge.reason,
                token_estimate=token_estimate,
                latency_ms=latency_ms,
            )
            final_answer = answer
            final_score = judge.score

            if judge.score == 1:
                traces.append(trace)
                break

            # TODO: Học viên triển khai logic Reflexion tại đây # (done)
            # 1. Kiểm tra nếu agent_type là 'reflexion' và chưa hết số lần attempt
            # 2. Gọi hàm reflector để lấy nội dung reflection
            # 3. Cập nhật reflection_memory để Actor dùng cho lần sau
            if self.agent_type == "reflexion" and attempt_id < self.max_attempts:
                ref, ref_tokens, ref_latency = reflector(example, attempt_id, judge)
                reflections.append(ref)
                reflection_memory.append(ref.next_strategy)
                # Account for reflector tokens/latency in this trace
                trace = AttemptTrace(
                    attempt_id=attempt_id,
                    answer=answer,
                    score=judge.score,
                    reason=judge.reason,
                    token_estimate=token_estimate + ref_tokens,
                    latency_ms=latency_ms + ref_latency,
                )

            traces.append(trace)

        total_tokens = sum(t.token_estimate for t in traces)
        total_latency = sum(t.latency_ms for t in traces)
        failure_mode = (
            "none"
            if final_score == 1
            else FAILURE_MODE_BY_QID.get(example.qid, "wrong_final_answer")
        )
        return RunRecord(
            qid=example.qid,
            question=example.question,
            gold_answer=example.gold_answer,
            agent_type=self.agent_type,
            predicted_answer=final_answer,
            is_correct=bool(final_score),
            attempts=len(traces),
            token_estimate=total_tokens,
            latency_ms=total_latency,
            failure_mode=failure_mode,
            reflections=reflections,
            traces=traces,
        )


class ReActAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(agent_type="react", max_attempts=1)


class ReflexionAgent(BaseAgent):
    def __init__(self, max_attempts: int = 3) -> None:
        super().__init__(agent_type="reflexion", max_attempts=max_attempts)
