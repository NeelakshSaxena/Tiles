# Architecture notes

No architecture is implemented yet (Phase 0 does not build the Transformer).

Working baseline (DECISIONS D-008, **Proposed**): dense decoder-only Transformer with pre-norm
RMSNorm, SwiGLU FFN, RoPE, grouped-query attention, tied embeddings, no biases, random init.

Open variables to settle by ablation in Phase 4, with evidence written up in `docs/experiments/`:

| Variable | Candidates | Why it matters (see RESEARCH_LOG) |
|---|---|---|
| Depth vs width | deep-thin vs balanced at equal params | MobileLLM finds depth helps below 1B (R-02) |
| KV heads | 1 (MQA), 2, 4, 8 | KV-cache memory vs quality (R-02, R-07) |
| Vocabulary | 32k / 49k / 64k | Embedding share of params vs sequence length (R-04) |
| FFN ratio | ~8/3·d and neighbours | Param allocation |
| Weight sharing | none vs block-wise repeat | MobileLLM-LS gains at no size cost (R-02) |
| Context length | 2k pre-train, extend later | Compute vs long-context ability |

Rule: any component outside what llama.cpp / ExecuTorch support must show a measured gain that
justifies writing and maintaining custom inference kernels (CONSTRAINTS D3).

Parameter-count arithmetic for candidate configs will live here once Phase 1 code exists, so the
numbers come from code, not hand calculation.
