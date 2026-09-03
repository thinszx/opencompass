# HealMed

HealMed is a multilingual medical benchmark with MCQA, NLI, and open-ended QA
subsets. The public release contains 14 language-specific test files, while the
paper procedure evaluated the nine languages configured here.

- Upstream dataset: <https://huggingface.co/datasets/li-lab/HealMed>
- Pinned revision: `3f8196dd78ad22c7ae0ac5313eb6184c5f33a9c8`
- Dataset license: CC BY 4.0
- Paper procedure: zero-shot, with exact option-letter accuracy for MCQA/NLI and
  a five-dimension LLM judge for open-ended QA.

The open-ended QA judge uses the shared `GenericLLMEvaluator` and an
OpenAI-compatible model. Set `OC_JUDGE_MODEL` and either `OC_JUDGE_API_KEY` or `OPENAI_API_KEY`.
Set `OC_JUDGE_API_BASE` when a non-default OpenAI-compatible endpoint is used.
