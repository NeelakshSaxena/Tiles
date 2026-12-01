# Research log

Append-only. Each entry: date, question, sources, claims, evidence type, limitations, and what it
means for Tiles. Evidence types:

- **Measured**: reported experimental result in the cited source.
- **Derived**: our arithmetic from measured or published numbers.
- **Speculative**: our expectation; must be tested before it drives a decision.

Source verification: entries marked ✔ were opened/confirmed via web search on the logged date.
Entries marked ◦ are cited from prior knowledge of well-known papers; the arXiv id is given so it
can be checked, but the page was not re-fetched in that session.

---

## 2026-12-02 · Phase 0 survey

### R-01 Scaling laws and token budgets

| Source | Date | |
|---|---|---|
| Kaplan et al., *Scaling Laws for Neural Language Models*, https://arxiv.org/abs/2001.08361 | 2020-01 | ◦ |
| Hoffmann et al., *Training Compute-Optimal LLMs* (Chinchilla), https://arxiv.org/abs/2203.15556 | 2022-03 | ◦ |
| Sardana et al., *Beyond Chinchilla-Optimal: Accounting for Inference in LM Scaling Laws*, https://arxiv.org/abs/2401.00448 | 2023-12 | ✔ |
| Muennighoff et al., *Scaling Data-Constrained Language Models*, https://arxiv.org/abs/2305.16264 | 2023-05 | ◦ |

- Claim (measured): compute-optimal training uses roughly 20 tokens per parameter.
- Claim (measured/modelled): when inference volume is large, smaller models trained on many more
  tokens minimise total cost; this is why 1–2B models are trained on trillions of tokens.
- Claim (measured): repeating data up to ~4 epochs costs little versus unique data; beyond that,
  returns fall quickly.
- Limitations: fits were made on specific data mixtures; constants do not transfer exactly.
- **Implication:** our limit is compute, not the law. With small budgets we should (a) fit our own
  small-scale laws on our own data, (b) spend scarce compute on data quality, (c) be honest that
  we cannot over-train like SmolLM2. See `docs/research/compute_feasibility.md`.

### R-02 Small-model architecture: depth, GQA, tying

| Source | Date | |
|---|---|---|
| Liu et al., *MobileLLM: Optimizing Sub-billion Parameter LMs for On-Device Use Cases*, ICML 2024, https://arxiv.org/abs/2402.14905 | 2024-02 (v2 2024-06) | ✔ |
| Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models*, https://arxiv.org/abs/2305.13245 | 2023-05 | ◦ |
| Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA), https://arxiv.org/abs/1911.02150 | 2019-11 | ◦ |
| Press & Wolf, *Using the Output Embedding to Improve Language Models*, https://arxiv.org/abs/1608.05859 | 2016-08 | ◦ |

- Claim (measured, MobileLLM): at 125M/350M, deep-and-thin beats wide-and-shallow at equal
  parameters; embedding sharing and GQA improve accuracy per parameter; their 350M model reached
  close to LLaMA-2-7B exact-match on their API-calling task.
- Claim (measured, GQA): GQA quality approaches multi-head attention while cutting KV cache by
  heads/kv_heads; inference speed approaches MQA.
- Claim (measured, Press & Wolf): tying input and output embeddings reduces parameters and can
  improve perplexity.
- Limitations: MobileLLM results are at ≤1.5B and on their data; the depth finding is strongest
  below 1B. Deep models are slower per token on some hardware (more sequential layers).
- **Implication:** tying matters most for us: with a 32k–64k vocabulary and d_model ~2048, the
  embedding matrix is 65–130M params, a large share of a 1–2B model. Depth/width is an ablation
  target, not an assumption.

### R-03 Components: RMSNorm, SwiGLU, RoPE

| Source | Date | |
|---|---|---|
| Zhang & Sennrich, *Root Mean Square Layer Normalization*, https://arxiv.org/abs/1910.07467 | 2019-10 | ◦ |
| Shazeer, *GLU Variants Improve Transformer*, https://arxiv.org/abs/2002.05202 | 2020-02 | ◦ |
| Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, https://arxiv.org/abs/2104.09864 | 2021-04 | ◦ |
| Touvron et al., *LLaMA*, https://arxiv.org/abs/2302.13971 | 2023-02 | ◦ |

- RMSNorm: drops mean-centering of LayerNorm; similar quality, cheaper (measured in source).
- SwiGLU FFN: better perplexity than ReLU/GELU FFN at equal compute (measured in source); uses
  three matrices, so hidden size is usually ~8/3·d to keep parameters equal.
- RoPE: relative positions via rotation; no learned position parameters; extendable with scaling
  methods later.
- These three plus pre-norm form the de-facto modern recipe (LLaMA and successors).
- Limitations: "de-facto" means widely adopted, not proven optimal at our scale.
- **Implication:** adopt as the Phase 1 baseline because they are well-understood and cheap to
  implement; keep each swappable for ablations (DECISIONS D-008).

### R-04 Vocabulary size and tokenizer

| Source | Date | |
|---|---|---|
| Tao et al., *Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies*, NeurIPS 2024, https://arxiv.org/abs/2407.13623 | 2024-07 | ✔ |
| Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (BPE), https://arxiv.org/abs/1508.07909 | 2015-08 | ◦ |
| Kudo & Richardson, *SentencePiece*, https://arxiv.org/abs/1808.06226 | 2018-08 | ◦ |

- Claim (measured, 33M–3B models): optimal vocabulary grows with compute; many models use
  vocabularies smaller than optimal.
- Trade-off (derived): bigger vocab means fewer tokens per text (cheaper sequences, more
  effective context) but a bigger embedding/unembedding matrix and logits cost, which hurts
  small models and on-device memory most.
- Limitations: optimum depends on data language mix; we are English+code first.
- **Implication:** train our own byte-level BPE (no unknown tokens, handles code). Ablate
  ~32k vs ~49k vs ~64k at small scale. A vocab under 65,536 keeps token ids in uint16, halving
  dataset storage. Reserve special tokens for chat roles and tool calls up front.

### R-05 Data quality, filtering, deduplication

| Source | Date | |
|---|---|---|
| Lee et al., *Deduplicating Training Data Makes Language Models Better*, https://arxiv.org/abs/2107.06499 | 2021-07 | ◦ |
| Penedo et al., *The FineWeb Datasets*, https://arxiv.org/abs/2406.17557 | 2024-06 | ◦ (cited in SmolLM2 ✔) |
| Li et al., *DataComp-LM*, https://arxiv.org/abs/2406.11794 | 2024-06 | ◦ (cited in SmolLM2 ✔) |
| Gunasekar et al., *Textbooks Are All You Need* (phi-1), https://arxiv.org/abs/2306.11644 | 2023-06 | ◦ |
| Allal et al., *SmolLM2*, https://arxiv.org/abs/2502.02737 | 2025-02 | ✔ |

- Claim (measured): exact + near-duplicate removal (suffix arrays, MinHash) reduces memorisation
  and improves efficiency.
- Claim (measured): model-based quality classifiers (e.g. educational-value scoring) improve
  downstream results at equal tokens.
- Claim (measured, SmolLM2): for small models data curation has outsized influence; they used a
  multi-stage mix of web, math, code and instruction data, with stage-wise re-weighting, and built
  new datasets (FineMath, Stack-Edu, SmolTalk) when existing ones were too small or low quality.
- Limitations: benchmark gains from filtering can partly reflect benchmark-similar data; check for
  contamination.
- **Implication:** data quality is our main lever given limited compute. Phase 2 builds dedup,
  filtering, decontamination against our eval sets, and manifests with licences.

### R-06 Reference small-model recipes (for context, not to copy)

| Source | Date | |
|---|---|---|
| Zhang et al., *TinyLlama*, https://arxiv.org/abs/2401.02385 and https://github.com/jzhang38/TinyLlama | 2024-01 | ✔ |
| HF, *SmolLM3: smol, multilingual, long-context reasoner*, https://huggingface.co/blog/smollm3 | 2025-07-08 | ✔ |
| Hu et al., *MiniCPM*, https://arxiv.org/abs/2404.06395 | 2024-04 | ◦ (cited in SmolLM2 ✔) |
| Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, https://arxiv.org/abs/2405.18392 | 2024-05 | ◦ (cited in SmolLM2 ✔) |

- TinyLlama (measured): 1.1B, 3T tokens, 24k tok/s per A100-40G, 56% MFU, 3,456 A100-h per 300B
  tokens. Our throughput anchor.
- SmolLM3 (reported): 3B trained on 384 H100s; dual-mode reasoning; mid-training on 140B
  reasoning tokens then SFT and preference optimisation (APO); fully open recipe.
- MiniCPM / Hägele (measured): warmup-stable-decay (WSD) LR schedules allow continuing training
  and cheap "cool-down" evaluations, useful when total budget is unknown in advance, which is
  exactly our case.
- **Implication:** use a WSD-style schedule so a run can be extended if more compute appears.

### R-07 Quantised inference (4-bit, 8-bit) and KV cache

| Source | Date | |
|---|---|---|
| Dettmers et al., *LLM.int8()*, https://arxiv.org/abs/2208.07339 | 2022-08 | ◦ |
| Frantar et al., *GPTQ*, https://arxiv.org/abs/2210.17323 | 2022-10 | ◦ |
| Lin et al., *AWQ*, https://arxiv.org/abs/2306.00978 | 2023-06 | ◦ |
| llama.cpp (GGUF formats), https://github.com/ggml-org/llama.cpp | ongoing | ◦ |

- Claim (measured): 8-bit weight inference is near-lossless for most models; 4-bit post-training
  quantisation (GPTQ/AWQ/k-quants) typically costs a small, model-dependent quality drop.
- Observation (widely reported, not measured by us): small models tend to lose relatively more
  from 4-bit quantisation than large ones.
- KV cache size (derived): see compute_feasibility.md §2.4; GQA is what keeps long context in 8 GB.
- **Implication:** quantisation quality must be measured on our model, per benchmark; consider
  quantisation-aware training late in Phase 8 if 4-bit loss is large.

### R-08 Mobile inference runtimes

| Source | Date | |
|---|---|---|
| ExecuTorch (PyTorch on-device runtime), https://github.com/pytorch/executorch, docs https://docs.pytorch.org/executorch/stable/index.html | ongoing; repo checked 2026-12-02 | ✔ |
| llama.cpp, https://github.com/ggml-org/llama.cpp | ongoing | ◦ |
| MLC LLM, https://llm.mlc.ai | ongoing | ◦ |

- ExecuTorch (from repo): Android backends XNNPACK (CPU), Vulkan, Qualcomm, MediaTek, Arm,
  Samsung; iOS backends XNNPACK, Core ML, MLX (experimental).
- llama.cpp: GGUF, k-quants, CPU-first with GPU backends; easiest path for a custom LLaMA-like
  architecture *if* our architecture maps onto a supported one.
- **Implication (important):** a novel architecture that llama.cpp/ExecuTorch do not support
  means writing our own runtime kernels. Keeping the model expressible as a standard decoder
  (RMSNorm/SwiGLU/RoPE/GQA) keeps deployment cheap. Any exotic component must justify that cost.

### R-09 Training from random initialisation on constrained hardware

| Source | Date | |
|---|---|---|
| Micikevicius et al., *Mixed Precision Training*, https://arxiv.org/abs/1710.03740 | 2017-10 | ◦ |
| Rajbhandari et al., *ZeRO*, https://arxiv.org/abs/1910.02054 | 2019-10 | ◦ |
| Chen et al., *Training Deep Nets with Sublinear Memory Cost*, https://arxiv.org/abs/1604.06174 | 2016-04 | ◦ |
| Dettmers et al., *8-bit Optimizers via Block-wise Quantization*, https://arxiv.org/abs/2110.02861 | 2021-10 | ◦ |
| Dao et al., *FlashAttention*, https://arxiv.org/abs/2205.14135 | 2022-05 | ◦ |

- Memory per parameter, activation checkpointing, bf16 and 8-bit optimisers: see
  compute_feasibility.md §1–3.
- PyTorch's built-in `scaled_dot_product_attention` provides fused attention without installing
  flash-attn (to verify on Windows in Phase 1).
- **Implication:** local training ceiling ≈ 300M (comfortable) to 500M (tight).

### R-10 Reasoning training

| Source | Date | |
|---|---|---|
| Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning*, https://arxiv.org/abs/2203.14465 | 2022-03 | ◦ |
| Shao et al., *DeepSeekMath* (GRPO), https://arxiv.org/abs/2402.03300 | 2024-02 | ◦ (cited in SmolLM2 ✔) |
| DeepSeek-AI, *DeepSeek-R1*, https://arxiv.org/abs/2501.12948 | 2025-01 | ◦ |
| Cobbe et al., *GSM8K / Training Verifiers*, https://arxiv.org/abs/2110.14168 | 2021-10 | ◦ (cited in SmolLM2 ✔) |

- Claim (measured, R1 report): RL with verifiable rewards elicits long reasoning in large models;
  for small models, distilling reasoning traces from a stronger model worked better than RL alone.
- Claim (measured): math/code data in pre- and mid-training improves reasoning benchmarks.
- Limitations: small-model RL is unstable and compute hungry; verifiable rewards exist only for
  math/code/tool-call-like tasks.
- **Implication:** plan = reasoning-rich mid-training data, then SFT on verified traces, then
  (optionally) RL with verifiable rewards on narrow tasks. Speculative until tested at small scale.

### R-11 Synthetic data and teachers

| Source | Date | |
|---|---|---|
| Gunasekar et al., phi-1 (above) | 2023-06 | ◦ |
| Xu et al., *Magpie*, https://arxiv.org/abs/2406.08464 | 2024-06 | ◦ (cited in SmolLM2 ✔) |
| Hinton et al., *Distilling the Knowledge in a Neural Network*, https://arxiv.org/abs/1503.02531 | 2015-03 | ◦ |
| Gemma Team, *Gemma 2*, https://arxiv.org/abs/2408.00118 | 2024-08 | ◦ (cited in SmolLM2 ✔) |

- Claim (measured): synthetic "textbook" and instruction data can make small models
  disproportionately strong on targeted skills; Gemma 2 small models were trained with
  logit distillation from a larger teacher.
- Risks: model collapse / homogeneity, teacher errors, benchmark contamination, and **licensing**:
  many model licences and API terms restrict using outputs to train other models.
- Local constraint (derived): an 8 GB GPU can run teachers up to ~7–8B at 4-bit; generation speed
  locally is UNKNOWN until measured, and caps synthetic-data volume.
- **Implication:** every teacher needs a licence/ToS check recorded in DECISIONS.md before use.
  Logit distillation needs the teacher's tokenizer to match ours or cross-tokenizer methods;
  sequence-level (text) distillation does not. Our weights remain ours either way (constraint 3–5).

### R-12 Tool use and conversation

| Source | Date | |
|---|---|---|
| Schick et al., *Toolformer*, https://arxiv.org/abs/2302.04761 | 2023-02 | ◦ |
| Patil et al., *Gorilla*, https://arxiv.org/abs/2305.15334 | 2023-05 | ◦ |
| Liu et al., *APIGen* (xLAM), https://arxiv.org/abs/2406.18518 | 2024-06 | ✔ |
| Rafailov et al., *DPO*, https://arxiv.org/abs/2305.18290 | 2023-05 | ◦ (cited in SmolLM2 ✔) |
| Zhou et al., *IFEval*, https://arxiv.org/abs/2311.07911 | 2023-11 | ◦ (cited in SmolLM2 ✔) |

- Claim (measured, APIGen): function-calling data verified by format check, real execution and
  semantic check let a 1B model beat GPT-3.5-Turbo on the Berkeley Function-Calling Benchmark
  (their reported result).
- Claim (measured, MobileLLM): even 350M models can be competitive on narrow API-calling tasks.
- **Implication:** tool use is the most promising "beat bigger models" area for a small model:
  narrow, verifiable, data-driven. Design the chat/tool template and special tokens before
  pre-training ends. Preference optimisation (DPO-family) is cheap enough for small models.

### Open questions (to resolve with experiments, not reading)

1. Actual sustained throughput of the RTX 4060 Laptop (Phase 1).
2. Best vocab size for our data at 1–2B (Phase 4 ablation + Tao et al. law).
3. Depth/width at 1–2B: does MobileLLM's deep-thin result hold above 1B?
4. Which free compute is actually available to this account (Kaggle TPU, TRC).
5. Which teacher models' licences permit output use for training.

---

## 2026-12-02 · Pivot to pretrained open base (DECISIONS D-012)

### R-13 Model merging

| Source | Date | |
|---|---|---|
| Wortsman et al., *Model Soups*, https://arxiv.org/abs/2203.05482 | 2022-03 | ◦ |
| Ilharco et al., *Editing Models with Task Arithmetic*, https://arxiv.org/abs/2212.04089 | 2022-12 | ◦ |
| Yadav et al., *TIES-Merging*, https://arxiv.org/abs/2306.01708 | 2023-06 | ◦ |
| Yu et al., *Language Models are Super Mario* (DARE), https://arxiv.org/abs/2311.03099 | 2023-11 | ◦ |
| Goddard et al., *Arcee's MergeKit*, https://arxiv.org/abs/2403.13257 ; repo https://github.com/arcee-ai/mergekit | 2024-03 | ◦ paper; licence news ✔ |

- Claim (measured): averaging weights of models fine-tuned from the same initialisation often
  matches or beats the best single model (soups); "task vectors" (fine-tuned minus base) can be
  added and scaled; TIES (trim, sign-resolve) and DARE (random drop + rescale) reduce interference
  when combining several task vectors.
- Limitations: works only within one base lineage (same architecture and init); gains are
  task-dependent and can regress other skills; most evidence is on larger models than ours, so
  benefit at ~0.5B is **speculative until measured** on our harness.
- Tooling: MergeKit was relicensed back to GNU LGPL v3 on 2025-10-31 (Arcee announcement, seen
  via secondary reports on 2026-12-02; confirm in repo before installing).
- **Implication:** merging is the cheapest first experiment: no GPU training, minutes per merge.
  Needs several same-base Apache variants, which is why D-013 recommends the Qwen2.5-0.5B family.

### R-14 Base-model licences (checked on Hugging Face Hub metadata, 2026-12-02) ✔

Apache-2.0: SmolLM2-135M/360M/1.7B (+Instruct), Qwen2.5-0.5B (+Instruct, Coder, Coder-Instruct),
Qwen3-0.6B-Base, Qwen3-1.7B-Base, Qwen3-1.7B, OLMo-2-0425-1B, TinyLlama_v1.1, Pythia-410m.
Not Apache/MIT: Llama-3.2-1B (llama3.2 licence, gated). Hub tags are metadata only; the LICENSE
files must still be read before download (CONSTRAINTS L6). Details and shortlist in D-013.
