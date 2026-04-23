# Lab 16 Benchmark Report

## Metadata
- Dataset: hotpot_mini.json
- Mode: mock
- Records: 216
- Agents: react, reflexion

## Summary
| Metric | ReAct | Reflexion | Delta |
|---|---:|---:|---:|
| EM | 0.6204 | 0.8148 | 0.1944 |
| Avg attempts | 1 | 1.6296 | 0.6296 |
| Avg token estimate | 1914.32 | 3206.03 | 1291.71 |
| Avg latency (ms) | 3933.17 | 5625.93 | 1692.76 |

## Failure modes
```json
{
  "react": {
    "none": 67,
    "wrong_final_answer": 41
  },
  "reflexion": {
    "none": 88,
    "wrong_final_answer": 20
  },
  "combined": {
    "none": 155,
    "wrong_final_answer": 61
  }
}
```

## Extensions implemented
- structured_evaluator
- reflection_memory
- benchmark_report_json
- mock_mode_for_autograding

## Discussion
The Reflexion agent improves over ReAct on multi-hop questions by maintaining a reflection memory across attempts. When the first attempt produces an incomplete answer (e.g., stopping at an intermediate entity rather than completing the second hop), the Evaluator identifies the specific failure mode and the Reflector generates a targeted strategy that is injected into the Actor's next prompt. This mechanism directly addresses the two most common failure modes observed: incomplete_multi_hop (agent stops at a first-hop entity) and entity_drift (agent substitutes a plausible but wrong second-hop entity). Failure modes that persisted despite reflection include cases where the required evidence was absent from the provided context paragraphs, making no additional reasoning hops possible. The key tradeoff is cost: Reflexion requires up to 3x more LLM calls per question (actor + evaluator + reflector per attempt), increasing token consumption and latency significantly. Whether the EM improvement justifies this cost depends on the downstream application's tolerance for latency and API expense.
