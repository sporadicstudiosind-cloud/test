# R1: looping and adaptive compute

Scope: looped / recurrent-depth / adaptive-compute LMs, old and new, for a ~100M "Iridium-2" design. Confidence tags: VERIFIED = checked against the arXiv abstract page or the paper's own text via fetch/search; UNVERIFIED = secondary summary or could not confirm the number. Full paper tables were not read, so token budgets and small-model numbers are often missing.

## Findings

**1. Universal Transformer + ACT (Dehghani et al., 2018)**
- Idea: one weight-tied transformer block applied repeatedly over depth; ACT gives each position a learned halting count.
- Result: SOTA claims on bAbI and LAMBADA at the time; ACT reportedly improves accuracy as well as saving compute. Exact bAbI tables not retrieved.
- Scale/tokens: small, research-scale tasks; no modern token budget.
- Replication: not an issue; the architecture was widely reimplemented.
- Source: https://arxiv.org/abs/1807.03819
- Confidence: VERIFIED (claims) / UNVERIFIED (exact numbers)
- Relevance to 100M: high as a baseline for weight sharing. The known failure mode is that ACT halting is hard to train and tends to collapse to fixed depth at LM scale.

**2. PonderNet (Banino et al., 2021)**
- Idea: halting modeled as a geometric-style distribution, which gives a differentiable, unbiased-ish expected loss over halting steps. Fixes ACT's instability.
- Result: better than earlier adaptive-computation methods, extrapolates to harder inputs, matched SOTA on a QA benchmark with less compute. Workshop paper (AutoML 2021). No LM-scale numbers.
- Source: https://arxiv.org/abs/2107.05407
- Confidence: UNVERIFIED for numbers (abstract text not retrieved; only summaries).
- Relevance to 100M: the halting loss is reusable, but it has not been shown to help next-token LM training at scale.

**3. Mixture-of-Depths (Raposo et al., 2024)**
- Idea: per-layer top-k router; only k tokens get attention and MLP compute, the rest skip the block. Static shapes.
- Result: matches baseline at equal FLOPs and wall-clock training, with a fraction of the per-forward FLOPs and up to ~50% faster sampling steps. One variant improves log-prob by up to 1.5% at isoFLOP.
- Source: https://arxiv.org/abs/2404.02258
- Confidence: VERIFIED for the direction of the claim (search summary of the arXiv listing); the exact percentages are UNVERIFIED.
- Relevance to 100M: good. It is simple to add to a dense transformer and gives a clear per-token compute knob. Gains are isoFLOP and modest, not a jump in capability.

**4. Mixture-of-Recursions (MoR) (Bae et al., KAIST/Mila/Google, 2025)**
- Idea: one shared stack of layers reused across recursion steps, plus token-level routers that choose each token's recursion depth. Only still-active tokens are computed at deeper steps, so KV caching is restricted to them.
- Result (author claims): at equal training FLOPs and smaller sizes, lower validation perplexity and higher few-shot accuracy than vanilla and recursive baselines, plus higher throughput. Models span 135M to 1.7B parameters. The abstract gives no numbers.
- Replication: none found; reported results are the authors'. A public repo exists (raymin0223/mixture_of_recursions).
- Source: https://arxiv.org/abs/2507.10524 (NeurIPS 2025 poster: https://neurips.cc/virtual/2025/loc/san-diego/poster/118085)
- Confidence: VERIFIED for setup and claims; numbers UNVERIFIED (in the tables, not fetched).
- Relevance to 100M: the most directly relevant. Its 135M size is exactly our regime, and it combines parameter sharing (small on-disk model) with per-token depth (compute knob). Start here.

**5. Huginn-0125 / recurrent depth (Geiping et al., 2025)**
- Idea: a prelude, a recurrent core iterated with a random number of steps during training (truncated backprop), and a coda. Test-time compute is scaled by unrolling the core more. Latent reasoning, not chain of thought.
- Result: 3.5B parameters, 800B training tokens, on AMD MI250X. Reasoning benchmarks improve with more test-time recurrence, in some cases substantially, up to an equivalent of ~50B-parameter compute. Authors call it a proof of concept.
- Replication: no independent benchmark replication found. The 2025 reproduction report (arXiv 2510.14961) explicitly did not load Huginn-0125 weights. Community forks are packaging, not evaluation.
- Sources: https://arxiv.org/abs/2502.05171 ; https://huggingface.co/tomg-group-umd/huginn-0125
- Confidence: VERIFIED for parameters, tokens, and claims (abstract fetch); benchmark numbers UNVERIFIED.
- Relevance to 100M: the recurrent-training recipe (random depth sampling, truncated backprop) transfers cheaply. The compute-equivalence headline is about test time, so it matters less for a model that must be cheap to run locally. The 800B-token budget is about 10x beyond our 30–100B budget; treat its absolute numbers as unreachable.

**6. Ouro / Scaling Latent Reasoning via Looped LMs (Zhu et al., Oct 2025)**
- Idea: LoopLM: pretraining with weight-tied layers looped in the forward pass, an entropy-regularized objective that learns per-input depth, and reasoning built into pretraining.
- Result: 1.4B and 2.6B models trained on 7.7T tokens, which the authors say match up to 12B SOTA LLMs on a range of benchmarks. Controlled experiments suggest gains come from better knowledge manipulation (composition, multi-hop), not more storage. Traces align more with outputs than explicit CoT.
- Replication: none found; independent summaries only (alphaXiv, ArXivIQ, not checked against the paper).
- Source: https://arxiv.org/abs/2510.25741 ; https://ouro-llm.github.io
- Confidence: VERIFIED for setup and claims; the "match 12B" claim is the authors' and benchmark list is UNVERIFIED.
- Relevance to 100M: the 7.7T-token scale is far outside budget. The knowledge-manipulation vs storage result is worth testing on Iridium at 100M, because a small model's weakness is usually storage. Looping could be a way to spend parameters on reasoning rather than facts.

**7. LoopFormer (Jeddi, Ciccone, Taati; ICLR 2026)**
- Idea: looped transformer trained on variable-length loop trajectories with a shortcut-consistency loss, so a user picks a depth/compute budget at inference without retraining.
- Result: authors report robust performance on language modeling and reasoning under tight compute, scaling with budget, and closing much of the gap to iso-FLOP non-looped models. No numbers retrieved from the abstract.
- Sources: https://arxiv.org/abs/2602.11451 ; https://loopformer.github.io ; poster https://iclr.cc/virtual/2026/poster/10009450
- Confidence: VERIFIED for venue and idea; quantitative claims UNVERIFIED.
- Relevance to 100M: high if we want one checkpoint that runs at several depths on a 16GB GPU or a phone. The shortcut-consistency loss is cheap to add.

**8. T-LoopFormer (arXiv 2609.15160, 2026)**
- Idea: token-level elastic depth with dynamic routing on top of LoopFormer.
- Result: abstract claims "robust" LM and zero-shot reasoning performance and "lowest decoding latency." No numbers.
- Source: https://arxiv.org/abs/2609.15160
- Confidence: UNVERIFIED (no numbers; claims are vague).
- Relevance to 100M: conceptually the MoR and LoopFormer ideas combined. Wait for an independent evaluation.

**9. Stabilizing recurrent dynamics / STARS (Yang et al., arXiv 2605.26733, 2026)**
- Idea: looped LMs become unstable as depth grows. STARS adds Jacobian spectral-radius regularization and random loop sampling.
- Result: reports reliable test-time scaling on arithmetic and reduced degradation with depth on complex math. No numbers in the abstract.
- Source: https://arxiv.org/abs/2605.26733
- Confidence: VERIFIED for the idea; numbers UNVERIFIED.
- Relevance to 100M: important. Instability is the practical risk when training looped models on small budgets, so a stability term is likely needed in any recipe.

**10. Retrofitting recurrence into pretrained models (arXiv 2511.07384, 2025)**
- Idea: convert a pretrained non-recurrent model into a depth-recurrent one with a curriculum that gradually increases effective depth.
- Result: performance preserved while compute drops; on math, recurrent conversions beat simply post-training the original at a fixed compute budget. No model sizes or token counts in the abstract.
- Source: https://arxiv.org/abs/2511.07384
- Confidence: VERIFIED for claim direction; numbers UNVERIFIED.
- Relevance to 100M: useful as a cheap path. We could distil a small dense model into a looped one, but that adds a teacher, which the owner has rejected as conventional.

**11. MobileLLM and layer sharing (Liu et al., ICML 2024)**
- Idea: deep-and-thin architecture for sub-billion models, with "immediate block-wise weight sharing" where adjacent blocks reuse weights. Sharing adds no parameters and only small latency. It is the closest existing evidence for sharing at ~100M–350M.
- Result (paper abstract as surfaced by search): MobileLLM is +2.7% and +4.3% accuracy over prior SOTA at 125M and 350M; the shared variant MobileLLM-LS adds a further +0.7% and +0.8%. MobileLLM-350M matches LLaMA-2 7B on API-calling exact match.
- Source: https://arxiv.org/abs/2402.14905
- Confidence: VERIFIED (abstract numbers via search; not re-fetched).
- Relevance to 100M: the most directly applicable to Iridium. Strong evidence that shared weights at 125M are nearly free. Its gains are modest and come mostly from architecture choices, not looping.

## Most promising for 100M (ranked)

1. **MoR-style shared stack + token-level depth routing.** The only published method tested at 135M with shared weights and per-token depth. Combines MobileLLM-style sharing (small weights) with MoD-style compute control. Risk: author-only results.
2. **Looped training with a stability term (STARS-style) and random depth sampling.** Huginn and STARS give the recipe; the stability term is needed for small-budget training. Low cost to try.
3. **LoopFormer-style budget conditioning.** One checkpoint, several depths. Useful for a local product where the GPU budget varies.
4. **MobileLLM block sharing as the base.** Lowest-risk gain at 100M with documented numbers.
5. **Mixture-of-Depths as a cheap add-on** to a dense baseline. Modest isoFLOP gains, simple to implement.

Reasoning: rank 1 is the most specific fit to 100M but rests on author-reported numbers. Ranks 2–4 are the lowest-risk pieces. Looping mainly helps reasoning, not facts, so its value at 100M depends on whether a small model can reason better at fixed storage.

## Overhyped or weak evidence

- **Huginn's test-time "equivalent to 50B" headline.** Compute-equivalence framing at inference time. One 3.5B model, no independent benchmark replication found.
- **Ouro's "matches 12B" claim.** Trained on 7.7T tokens; the benchmark list is not in the abstract. Scale is far beyond our budget.
- **MoR's "better at equal FLOPs."** Only author results; no replication found; numbers are in the tables, not checked.
- **PonderNet and UT/ACT.** Historically important, but evidence is at toy or task scale (bAbI, algorithmic tasks). Not shown to help LM pretraining.
- **T-LoopFormer and STARS.** Abstracts give no numbers; treat as directions, not results.

## Open questions

1. Does MoR's 135M result hold in an independent run at 30–100B tokens? No replication found.
2. Does looping trade storage for reasoning at 100M? Ouro's controlled claim suggests yes, but it was not tested at our scale.
3. Can a looped 100M model train stably on 30B tokens without a STARS-style stability term? Unknown.
4. What is the real throughput of MoR-style routing on a 7800 XT (ROCm), where small kernels and irregular token gathering may erase the FLOP savings?
5. Do the LoopFormer and MoR losses combine, or do they conflict?
6. Huginn's reproduction gap: the 2025 reproduction report did not test the model. Someone needs to load the weights and run its benchmarks before we trust the scaling curve.
