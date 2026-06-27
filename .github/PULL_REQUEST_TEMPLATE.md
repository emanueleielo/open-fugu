## What and why

<!-- One paragraph: what this PR does and the motivation behind it. Link the issue it closes if applicable. -->

## Checklist

- [ ] `ruff check .` passes
- [ ] `FUGU_MOCK=1 pytest` passes
- [ ] All LLM I/O goes through LangChain (no raw provider SDK calls in `src/`)
- [ ] Both coordinators remain LangGraph graphs returning `str` + accepting a `CostLedger`
- [ ] Any new non-obvious constant carries a `[CODE]`/`[EXEC]`/`[DATA]`/`[INFER]` provenance tag
