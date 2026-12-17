# H1: broad sweep

Scope: what the eight researchers (r1-r8) did not cover, plus current small-model state of the art. About 31 web searches and 3 page fetches (abstracts only). VERIFIED = abstract read via WebFetch or a primary page; otherwise the claim came from a search snippet and is UNVERIFIED. Full tables were not read for most items.

Already covered on the board (only briefly noted here): MoE specialization (r8), Muon in the training notes (r6), Engram-style memory (r4), QK-norm/muP/value residuals inside IMU-1 (r6), Canon in latent reasoning (r2), Ouro/looped LMs (r1, r8), cross-tokenizer distillation (r6, r7).

## Findings

**1. Canon layers (Allen-Zhu, Physics of LMs 4.1)**
- Idea: a depthwise causal conv, kernel size 4, added at four positions in a Transformer. Under 0.2% of parameters. Lets information move between neighboring tokens.
- Result: about 2x reasoning depth on synthetic tasks; lifts NoPE to RoPE level and brings linear attention close to Mamba2/GDN. Validated at about 1.3B params / 100B tokens (abstract). Part 4.2 (arXiv 2611.24963) reports that the GDN-vs-GLA gap almost disappears once both have Canon.
- Source: https://arxiv.org/abs/2512.17351 ; https://arxiv.org/abs/2611.24963
- Status: abstract VERIFIED (2x, 1.3B/100B, NoPE/linear-attention claims). Tables UNVERIFIED.
- Relevance to 100M: very high per parameter. Nearly free in FLOPs and parameters. Cheap ablation to add to any base architecture.

**2. Gated attention (Qwen team, NeurIPS 2025 oral)**
- Idea: head-specific sigmoid gate applied after scaled dot-product attention output. Adds non-linearity to the low-rank value/output path, removes attention sinks, and makes training tolerant of larger learning rates.
- Result: over 30 variants on 15B MoE and 1.7B dense models trained on 3.5T tokens. Used in Qwen3-Next.
- Source: https://arxiv.org/abs/2505.06708
- Status: VERIFIED via search abstract summary (not fetched directly). Numbers UNVERIFIED.
- Relevance to 100M: high. Almost zero parameter cost. Also a candidate fix for the attention-sink and LR-sensitivity issues that small models hit at high LR.

**3. IMU-1 (Jan 2026): sample-efficient small LM recipe**
- Idea: a recipe, not a new block. Interventions: QK-norm attention, per-head gating, value residuals (a learned mix with layer-1 values, normalized, initialized to standard attention), LayerNorm scaling, NorMuon with cautious weight decay, muP, and a three-stage schedule with post-hoc EMA of checkpoints. Ablations on a 70M proxy.
- Result: 430M params, 72B tokens. Claims to beat SmolLM-360M (600B tokens) and approach SmolLM2-360M (4T tokens). Claims benchmark results near models trained on 56x more data. Ablation table not read.
- Source: https://arxiv.org/abs/2602.02522 ; https://arxiv.org/html/2602.02522v1
- Status: abstract VERIFIED (430M, 72B, interventions). Comparison numbers UNVERIFIED.
- Relevance to 100M: the closest published match to Iridium-2 in token budget. Its 70M-proxy ablation method is a template for us.

**4. Hyper-connections (ByteDance, ICLR 2025) and the follow-ups**
- Idea: widen the residual stream into n parallel streams with learned depth- and width-connections. Parameter and FLOP cost is almost zero.
- Result: consistent gains over residual connections in dense and sparse LM pretraining (paper). Follow-ups: Frac-Connections (arXiv 2503.14125) splits the hidden state rather than widening it, to cut memory traffic. mHC (DeepSeek, arXiv 2512.24880, ICML 2026) constrains the residual mixing to doubly stochastic matrices via Sinkhorn-Knopp, restoring stability; reports 6.7% time overhead at n=4. DeepSeek V4 uses mHC.
- Sources: https://arxiv.org/abs/2409.19606 ; https://arxiv.org/abs/2512.24880 ; https://arxiv.org/abs/2503.14125
- Status: existence and abstract claims VERIFIED via search; numbers UNVERIFIED.
- Relevance to 100M: medium-high. Extra streams add memory traffic, which matters on a 16 GB card. mHC is the stable version if we use it at all.

**5. Hyperloop Transformers (MIT, arXiv 2604.21254, April 2026)**
- Idea: a looped transformer where only the middle block is recurrent, and it has hyper-connections after each loop. Combines recurrence and wide residuals.
- Result (abstract, VERIFIED): competitive with depth-matched and mHC Transformer baselines at about 50% fewer parameters, and this holds after post-training weight quantization. Perplexity numbers from secondary summaries conflict (one says 240M Hyperloop vs 480M standard; another says 136M vs 238M, PPL 14.40 vs 14.65). UNVERIFIED.
- Source: https://arxiv.org/abs/2604.21254
- Relevance to 100M: high. A direct "intelligence per parameter" claim via parameter reuse. Needs a fair check against a tuned small baseline before trusting.

**6. nGPT (NVIDIA, ICLR 2025)**
- Idea: keep embeddings, weight matrices and hidden states on the unit hypersphere; residuals become learned interpolations on the sphere.
- Result: authors claim 4-20x fewer training steps to the same accuracy. NVIDIA's own reproduction code notes that bf16 hurts baseline GPT much more than nGPT, so the speedup may be overstated for bf16 baselines.
- Source: https://arxiv.org/abs/2410.01131 ; https://github.com/NVIDIA/ngpt
- Status: paper claim VERIFIED as stated; reproduction caveat from the repo README (via search) UNVERIFIED in detail.
- Relevance to 100M: medium. Worth a reproduction test at 100M. Use fp32 baselines.

**7. Gemma 3 270M and small-model stats (Google, Aug 2025)**
- Idea: a 270M model with a 256k vocabulary. About 170M params are embeddings and about 100M are transformer blocks. Local/global attention, 4 heads, 1 KV head, 32K context.
- Result: 6T pretraining tokens. IFEval 51.2 (instruct). Google's comparisons with SmolLM2-360M and Qwen2.5-0.5B are internal, unverified per The Register.
- Source: https://developers.googleblog.com/en/introducing-gemma-3-270m/ ; https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-270m/
- Relevance: a reminder that for a 100M-class model, the embedding table can dominate parameters. Iridium-2 should measure this share and consider a smaller vocabulary or tied embeddings.

**8. MobileLLM (Meta, ICML 2024) and MobileLLM-R1 (ICLR 2026)**
- MobileLLM (arXiv 2402.14905): deep-and-thin layout, embedding sharing (about 11.8% of params at 125M for 0.2-point drop), GQA, and block-wise weight sharing (LS variants, +0.7/+0.8). CC-BY-NC license for the repo.
- MobileLLM-R1 (arXiv 2509.24945, v3 Feb 2026): a 950M reasoning model reaches Qwen3-0.6B-level reasoning on several benchmarks using about 11.7% of Qwen3's tokens (4.2T vs 36T). Data-ablation finding: small models are much more sensitive to data noise. Open recipe and data mixing ratios released.
- Status: abstract-level VERIFIED via search; the 11.7% token figure appeared in the snippet and is UNVERIFIED against the table. MobileLLM-Pro was not found.
- Relevance to 100M: high. The deep-thin and embedding-sharing results are the closest recipe for a 100M target. The R1 data-sensitivity finding argues for heavy data curation.

**9. SmolLM3 (Hugging Face, July 2025) and the Smol Training Playbook**
- 3B model, 11.2T tokens, three pretraining stages, mid-training with 128k context. Published nanotron configs with data weights. Ablations and failures are in the Playbook.
- Source: https://www.huggingface.co/blog/smollm3 ; https://www.slideshare.net/slideshow/the-smol-training-playbook-the-secrets-to-building-world-class-llms/284009476
- Status: blog claims VERIFIED via search; token count from blog snippet. No 2026 successor found in search.
- Relevance: the most complete public recipe for data mixing. Use its data weights as a starting prior, but note it targets 3B and 11T tokens, far beyond our budget.

**10. BitNet b1.58 2B4T (Microsoft, arXiv 2504.12285)**
- Ternary weights {-1, 0, +1} trained from scratch on 4T tokens; squared-ReLU FFN. Claims parity with full-precision models of similar size at much lower memory and energy. Work in progress per arXiv label. Benchmark tables not read.
- Source: https://arxiv.org/abs/2504.12285
- Status: UNVERIFIED for numbers.
- Relevance: a memory-speed lever, not an intelligence lever. For a 100M model on a 16 GB GPU, the bottleneck is training compute, not inference memory. Low priority, but a 1.58-bit run is a cheap test if we ever want a cheaper deployment.

**11. Hymba (NVIDIA, ICLR 2025, arXiv 2411.13676)**
- Parallel attention and SSM heads in the same layer, learnable meta tokens, cross-layer KV sharing, partial sliding-window attention.
- Result: Hymba-1.5B matches Llama-3.2-3B on commonsense tasks with 3.49x speed and 14.72x smaller cache (per paper summary).
- Status: VERIFIED that it exists and the headline claims; numbers from search summary UNVERIFIED.
- Relevance: medium. Meta tokens are a cheap addition. The head mix is worth one ablation.

**12. Mixture-of-Recursions (arXiv 2507.10524, NeurIPS 2025)**
- Shared recursive blocks with per-token routers choosing the number of recursion steps; attention limited to active tokens.
- Result: Pareto frontier at 135M to 1.7B, at equal FLOPs and smaller size, lower perplexity and higher throughput (paper claim). Note r1/r3 cover recursion in general; this is the specific small-scale (135M) data point.
- Status: UNVERIFIED for numbers.

**13. Differential Transformer (arXiv 2410.05258, ICLR 2025 oral)**
- Two softmax maps subtracted to cancel attention noise. Claims about 65% of Transformer's size or tokens for the same LM loss (scaling curves). No small-model table found.
- Status: claim from abstract summary, UNVERIFIED numbers.
- Relevance: medium. An extra attention map costs about 2x attention parameters per head. Test at 100M with the 65% claim as the hypothesis.

**14. ResFormer / value residuals (arXiv 2410.17897, ACL 2025)**
- Value residual from layer 1 into all later layers. Claims the same loss with about 16% fewer params and 20% less data, on 20B tokens of SlimPajama. SVFormer shares first-layer values across all layers, halving the KV cache.
- Status: VERIFIED via search abstract.
- Relevance: high and cheap. IMU-1 uses a version of this. Test at 100M.

**15. Cross-tokenizer distillation: ALM (NeurIPS 2025, arXiv 2503.20083)**
- Approximate likelihood matching across aligned chunks of teacher and student tokenizers; works with a binarized f-divergence. Code in tokenkit. Reports better transfer than prior methods, including distilling a math-specialist model into a smaller general student.
- Status: VERIFIED abstract-level claims. Table numbers UNVERIFIED.
- Follow-up: X-Token (arXiv 2605.21699, May 2026), projection-guided cross-tokenizer distillation, multi-teacher across tokenizer families. UNVERIFIED.
- Relevance: directly useful for a Qwen4 teacher with a different tokenizer. A cheaper alternative for us: use the teacher to generate text and train on it, skipping logit matching. Logit KD may matter less than data at this scale.

**16. Top-k logit storage for pretraining distillation (Sparse Logit Sampling, arXiv 2503.16870; tail-aware 2026 follow-up arXiv 2602.20816)**
- Naive top-K caching biases the student toward over-confidence on the top-K tokens. Fix: importance-sampled sparse logits. The 2026 follow-up reports distilling about 2B tokens into 1B students within one week on one H100.
- Status: abstract-level claims VERIFIED via search; numbers UNVERIFIED.
- Relevance: practical for storage. Plan for sampled logits, not top-K.

**17. Small models and distillation from strong teachers (Li et al., Findings ACL 2025, arXiv 2502.12143)**
- Students of 3B and under do not reliably gain from long CoT or from larger teachers. Mix Distillation (mix long and short, or large and small-teacher traces) recovers gains: more than 7-8 points on MATH/AMC for Qwen2.5-3B (per version).
- Revisited in arXiv 2604.08880 (April 2026): argues prior capacity-gap studies lacked pre-distillation baselines.
- Status: VERIFIED claims at abstract level; per-model numbers UNVERIFIED.
- Relevance: strong evidence against the default "distill reasoning from the 35B teacher into 100M" plan. Test the student's own baseline first.

**18. Data quality ablations (2025-2026)**
- open-sci-ref (arXiv 2509.09009, AAAI 2026): at 1.3B/1.7B, Nemotron-CC-HQ > DCLM-baseline > FineWeb-Edu, with checkpoints released.
- FinePhrase (arXiv 2604.13977, April 2026): synthetic rephrasing; format and mix-in matter more than generator size. Generator sweep from Gemma 3 270M to 27B and SmolLM2 135M to 1.7B. Final config: SmolLM2-1.7B with four formats. Released dataset about 486B tokens.
- Scaling Laws Revisited (arXiv 2510.03313): data quality as an explicit term in scaling laws.
- Status: abstract-level VERIFIED via search; detailed numbers UNVERIFIED.
- Relevance: high. Dataset choice likely matters more than any architecture change at a 30-100B budget. Suggests a data-first plan with a fixed architecture.

**19. Muon at small scale**
- Muon (Kimi, arXiv 2502.16982): about 2x compute efficiency vs AdamW at compute-optimal scale, after adding weight decay and update-scale matching. Moonlight 16B MoE on 5.7T tokens.
- Independent caveat (secondary, UNVERIFIED): a third-party study (Wen et al., 2025) finds roughly 1.3-1.4x at 520M or less, falling to about 1.1x at 1.2B.
- modded-nanogpt speedrun uses NorMuon; steps-based track shows Muon variants at about 2,930 steps (aggregator, UNVERIFIED).
- Relevance: strong. Use Muon for 2D weights plus AdamW for embeddings, and budget a Muon-vs-AdamW ablation at 100M, since the claimed gain may shrink at small scale.

**20. Overtraining at small scale**
- "Beyond Chinchilla-Optimal" (arXiv 2401.00448): no saturation with more tokens per parameter across 150M-6B.
- "Test-Time Scaling Makes Overtraining Compute-Optimal" (arXiv 2604.01411, April 2026): if inference sampling is expected, smaller, more overtrained models are optimal.
- Seminar note (non-peer-reviewed): Chinchilla-optimal duration that works at 130M+ failed non-monotonically at 30-75M.
- Relevance: supports training the 100M model far past Chinchilla (300+ tokens/param) with 30-100B tokens. Expected and useful, but the sub-100M non-monotonic result means a small sweep is needed.

**21. Reproducibility notes**
- Mamba/linear attention vs Transformer (2026 Bangla MRL study): with five seeds, Mamba-family perplexity advantage held on Welch test; but single-seed architecture gaps often failed to replicate, and Mamba-3 is more seed-sensitive. Abstract only, UNVERIFIED in detail.
- HRM/TRM (from r3): ARC Prize found a same-size transformer within about 5 points when the pipeline was kept, so the gain is mostly from the outer loop.
- Rule for us: run 3 seeds for any architecture comparison at 100M.

## Most important things the other researchers missed (ranked)

1. **Cheap per-parameter architectural stack, tested together**: Canon layers (under 0.2% params, 2x reasoning depth claim), gated attention (head-wise sigmoid, removes sinks), value residuals (ResFormer), QK-norm. IMU-1 already combines these at 430M. Test this bundle first at 100M.
2. **Data quality is the main lever at a 30-100B budget**: Nemotron-CC-HQ vs DCLM vs FineWeb-Edu ablations; FinePhrase's finding that the rephrasing format and mix-in matter more than generator size; MobileLLM-R1's finding that small models are very sensitive to noise. This matters more than most architecture tweaks at this scale.
3. **Hyperloop / mHC / hyper-connections**: wide residual streams with recurrence at about 50% fewer params (abstract). Strongest published "intelligence per parameter" claim in 2026, but a fair baseline check is needed.
4. **Deep-thin layout and embedding sharing (MobileLLM)** plus the Gemma 270M observation that embeddings dominate a 100M model's parameter count. A 100M target needs to count embedding params explicitly.
5. **Muon with weight decay and a small-scale check**: 2x claim at large scale, possibly 1.1-1.4x at 500M-1B (secondary). Budget an ablation.
6. **Sampled logits (not top-K) and a student baseline before distillation**: the 502.12143 result says small students may not gain from strong teacher traces. Measure this before spending the teacher budget.
7. **Overtraining guidance**: well past Chinchilla is expected to help at this scale, but sub-100M curves are non-monotonic in one seminar note.

## Open questions

- Does the IMU-1 interventions bundle transfer to a 100M model at 30-100B tokens? Its ablations were at 70M on 72B tokens; we need its per-intervention table (arxiv.org/html/2602.02522v1, section 7, not read).
- Is the Hyperloop 50%-fewer-params claim real after a tuned baseline? Need Table 1 of arXiv 2604.21254 and the conflicting perplexity numbers reconciled.
- Does gated attention's effect survive at 100M, where attention sinks may be weaker?
- For Canon layers, how much of the 2x depth gain is synthetic-only? Part 4.2 says the gains persist at larger scale, but its numbers were not read.
- Muon vs tuned AdamW at 100M: the Wen et al. 2025 study needs to be found and checked.
- Which Qwen4 teacher logits can be exported, and at what cost? Cross-tokenizer ALM (arXiv 2503.20083) is the most likely path if logit KD is needed.
- Are there any 2026 sub-500M leaderboards with fixed recipes? Search found none; the closest are IMU-1 and MobileLLM-R1.
- Several search sources were secondary blogs and aggregators (Digg, DEV Community, press). Excluded from citations except where a primary paper was also found.
