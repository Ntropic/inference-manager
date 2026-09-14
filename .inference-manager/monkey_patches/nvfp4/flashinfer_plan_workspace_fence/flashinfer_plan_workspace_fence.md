# FlashInfer planner fence

- vLLM protects its own staged planner inputs.
- Direct XQA sometimes bypasses native planning.
- Standard FlashInfer decode/prefill still reuses a private pinned planning
  workspace without an ownership/lifetime guarantee.
- Remove our fence only after upstream adds an equivalent guarantee and the
  queued MTP4 patch-off regression passes.
