# R5: generation and tokenization paradigms

Scope: masked diffusion LMs, data-constrained diffusion claims, energy-based transformers, byte-level and dynamic tokenization, multi-token and concept-level prediction. Numbers were read from arXiv HTML pages unless marked "snippet" (search summary only) or UNVERIFIED. Nothing here has been replicated at 100M / 50B tokens by me.

## Findings

**1. Masked diffusion LMs (MDLM; Sahoo et al., NeurIPS 2024)**
- Idea: absorbing-state masked diffusion with a simplified ELBO; bidirectional denoiser.
- Key result: OpenWebText, 110M params. Retrained AR baseline 22.32 PPL at 33B tokens, 20.86 at 327B. MDLM bound 27.04 and 23.00 at the same budgets (snippet; table not fetched).
- Sources: https://arxiv.org/abs/2406.07524 ; https://github.com/kuleshov-group/mdlm
- Confidence: medium (headline numbers at 110M; the same paper reports a ~15-25% PPL gap to AR, so it is not better than AR on likelihood).
- Relevance to 100M: this is the closest matched-size baseline. At 100M, diffusion is worse on perplexity than AR at equal tokens.

**2. "Diffusion Beats Autoregressive in Data-Constrained Settings" (Prabhudesai et al., arXiv 2507.15857, NeurIPS 2025)**
- Idea: when unique data is fixed and epochs are repeated, masked diffusion keeps improving while AR overfits. Authors attribute this to random masking acting as implicit augmentation over token orderings.
- Key result (100M-param models, C4, 100M unique tokens): best AR val loss 3.71 (peaks ~50 epochs), best diffusion 3.55 (peaks ~500 epochs). Single-epoch, compute-matched: AR clearly better (7.07 vs 10.65).
- Downstream at 100M (accuracy %, AR / Diff): HellaSwag 27.4 / 30.2, ARC-E 35.6 / 37.8, BoolQ 46.0 / 49.4, SciQ 58.1 / 68.7, LAMBADA 10.9 / 15.2, PIQA 60.9 / 60.7 (AR wins). These are near chance for most tasks.
- Compute: the appendix diffusion run used about 1.24e20 FLOPs vs 4.32e18 for AR (about 29x), which the paper does not emphasize. Critical compute threshold C_crit ∝ U^2.174 (units unclear in the paper).
- Authors' own limitations: scaling laws fit over a limited range; hybrids not tested; the 2.3B run was stopped before convergence; augmentation analysis is preliminary.
- Sources: https://arxiv.org/html/2507.15857v4 ; https://diffusion-scaling.github.io
- Confidence: medium for the direction (replicated in shape by item 3), low for the magnitude.
- Relevance to 100M: decisive only in the regime of heavy repetition of a small unique corpus. Iridium's budget is 30-100B tokens. If that corpus is largely unique web text, AR is the compute-efficient choice; the diffusion advantage needs repetition, and the paper's own compute cost is about 29x.

**3. Rebuttal-style / replication evidence: Ni et al., "Diffusion Language Models are Super Data Learners" (arXiv 2511.03276)**
- Idea: same question as item 2, with compute-fixed and data-fixed sweeps.
- Key result: 1B-param DLM trained for 480 epochs on 1B unique tokens reaches 56% HellaSwag and 33% MMLU, vs AR 41% and 29%. "Data potential" >3x (a DLM on 0.5B unique tokens matches a converged AR on 1.5B). Crossover moves earlier with larger models and later with more unique data.
- Stated costs: DLMs need roughly >100x more training FLOPs to reach peak (approximate, per the paper's limitations section); inference costs 16x-4700x more per task. Hyperparameters were tuned for AR, so the comparison may favor AR.
- Source: https://arxiv.org/html/2511.03276v1
- Confidence: medium. It supports the data-efficiency claim while showing it is a compute trade.
- Relevance to 100M: same conclusion as item 2. Note that AR at 100M on 50B unique tokens is not data-starved.

**4. Controlled small-scale AR vs MDLM (arXiv 2603.22075, March 2026, single author)**
- Setup: TinyStories, 50M tokens, AR 123.6M vs MDLM 162.7M (MDLM 32% larger, not matched; the authors flag this as a confound). 20k steps.
- Result: AR converges faster and overfits after ~14k steps (val loss 1.589 best). MDLM still improving at 20k. Wall-clock cost of MDLM ~4.7% higher. Generation: MDLM more diverse, AR more repetitive. No downstream evaluation. The two losses are not directly comparable.
- Source: https://arxiv.org/html/2603.22075v1
- Confidence: low-medium (small, confounded, toy data).
- Relevance to 100M: useful as a cheap sanity-check experiment design, not as evidence either way.

**5. Uniform-state and interpolating diffusion scaling (arXiv 2602.15014, Feb 2026)**
- Key result: masked diffusion is about 12% more FLOP-efficient than the other diffusion families under cross-entropy. At 1.7B, uniform-state diffusion beats AR and masked diffusion on GSM8K despite worse validation PPL. The authors argue PPL is not a reliable cross-family metric.
- Source: https://arxiv.org/abs/2602.15014
- Confidence: medium on the claims (abstract only read; numbers not seen).
- Relevance to 100M: low direct relevance; the point about PPL not being comparable across paradigms matters for how we evaluate.

**6. LLaDA (arXiv 2502.09992) and LLaDA 2.0 (arXiv 2512.15745)**
- LLaDA 8B: trained from scratch on 2.3T tokens (about 0.13M H800-hours), claimed comparable to LLaMA3 8B on several zero/few-shot tasks; ARM baselines trained on the same data. Exact MMLU/GSM8K numbers not retrieved.
- LLaDA 2.0 (100B) is converted from AR checkpoints, so it is not a data-matched comparison. Its mini model scores 64.34 vs Ling-mini-2.0 at 65.77.
- Mercury (Inception Labs) and Dream 7B benchmark numbers: UNVERIFIED (no usable results retrieved).
- Confidence: medium for the broad claim (diffusion approaches AR at 8B when given large compute); none of these are at 100M.
- Relevance to 100M: scale-mismatched. Useful for the "diffusion is a viable product at 8B" framing only.

**7. Energy-based transformers (Gladstone et al., arXiv 2507.02092, ICLR 2026)**
- Idea: each (context, candidate) pair gets a scalar energy; prediction is energy minimization at inference (System-2-style "thinking").
- Key result (from the abstract): up to 35% higher scaling rate than Transformer++ (data, params, FLOPs, depth); 29% larger inference-time gain on language. Image denoising beats DiT with fewer forward passes.
- Correction: an earlier search summary said "35% faster pretraining"; the abstract says "scaling rate," which is a different quantity.
- Source: https://arxiv.org/abs/2507.02092 ; https://github.com/alexiglad/EBT
- Confidence: low-medium (abstract only; no size or token counts read; authors' own numbers).
- Relevance to 100M: the inference-time gain is the part that could matter for "smartness per parameter", but it multiplies inference cost. Not verified at 100M.

**8. Byte-level: MegaByte and SpaceByte (2023-2024)**
- MegaByte: fixed patches with a global and local transformer. 1.5B MegaByte generates ~40% faster than a 350M transformer at equal perplexity (snippet).
- SpaceByte: global blocks placed after spaces. Matches tokenized transformers at fixed compute. The authors estimate byte-level models need roughly 10x training FLOPs to match subword models.
- Sources: https://arxiv.org/html/2404.14408v3 ; https://ar5iv.labs.arxiv.org/html/2305.07185
- Confidence: medium.
- Relevance to 100M: the ~10x compute penalty is decisive for this budget unless the byte model is much cheaper per byte.

**9. Byte Latent Transformer (BLT; arXiv 2412.09871, Meta)**
- Idea: entropy-based dynamic patches; a small byte entropy model decides boundaries; a large global transformer runs per patch.
- Key result: 8B, 4T bytes. BLT-Entropy averages 61.1 on seven tasks vs Llama 3 at 60.0 (1T tokens). Trails on MMLU (57.4 vs 58.1). Robustness: noised HellaSwag 64.3 vs 56.9; CUTE 54.1 vs 27.5. Patch size 8 gives ~50% inference-FLOP savings. FLOP-matched crossover with BPE: ~150B bytes at 470M class.
- Limitations stated by authors: scaling laws derived for BPE; most architecture ablations at ≤1B; wall-clock may lag; entropy model trained separately (it is itself a 100M-param byte LM).
- Source: https://arxiv.org/html/2412.09871v1
- Confidence: medium-high for the numbers as reported; BLT's own authors did not show a 100M result.
- Relevance to 100M: the entropy-model overhead is about 100M parameters, which is the whole budget. Worth remembering if byte input is considered.

**10. H-Net / dynamic chunking (Hwang, Wang, Gu, arXiv 2507.07955, 2025)**
- Idea: learned, end-to-end chunking module inside the network; hierarchical stages.
- Key result (100B FineWeb-Edu, FLOP-matched): Large scale: BPE Transformer 760M 0.756 bpb / 53.3 avg; H-Net 2-stage 870M 0.743 / 55.5. XL: Transformer 1.3B 0.730 / 55.5; H-Net 2-stage 1.6B 0.715 / 58.2. Learned chunk size ~4.5-5 bytes, close to BPE. Crossover with Transformer at ~30B bytes for 2-stage at XL.
- Limitations stated by authors: hyperparameters and layer allocation not carefully tuned; ratio-loss weight fixed; BLT not used as baseline; robustness results from clean-data training only.
- Source: https://arxiv.org/html/2507.07955v2
- Confidence: medium-high (authors' own tables; no independent replication found).
- Relevance to 100M: the strongest matched-compute byte-level result I found, but at 680M-1.6B. The 2-stage gain (~0.012 bpb) is small. A 100M H-Net is an open question, not a known win.

**11. Multi-token prediction (Gloeckle et al., ICML 2024, arXiv 2404.19737)**
- Idea: auxiliary heads predict next n tokens from a shared trunk; can be dropped at inference or used for self-speculative decoding.
- Key result: 13B code models solve 12% more HumanEval and 17% more MBPP; up to 3x faster inference with 4-token heads; gains increase with model size; benefit on multi-epoch training retained. Small algorithmic tasks show better induction-head formation.
- Source: https://proceedings.mlr.press/v235/gloeckle24a.html ; https://arxiv.org/abs/2404.19737
- Confidence: high that the paper reports these; low-medium that the gain transfers to 100M (authors say gains grow with size).
- Relevance to 100M: cheapest candidate here. Adds a few extra output heads (small overhead) and can be ablated in a short run.

**12. Large Concept Models (Meta, arXiv 2412.08821) and SONAR-LLM (arXiv 2508.05305)**
- Idea: predict sentence embeddings (SONAR, 200 languages) autoregressively; diffusion or MSE in embedding space.
- Key result: 1.6B ablations on ~1.3T tokens; 7B / 2.7T for one arch. Diffusion variants win teacher-forced next-sentence metrics (contrastive accuracy 77.1% vs 69.1%). But on Cosmopedia instruction tuning, smaLlama 1.4B beats all LCM variants (ROUGE-L 34.9 vs 33.6), so the "beats same-size LLMs" headline is not supported by that table. SONAR-LLM: competitive at 39M-1.3B (abstract only).
- Sources: https://arxiv.org/html/2412.08821v2 ; https://arxiv.org/html/2508.05305v1
- Relevance to 100M: the frozen SONAR encoder alone is larger than the budget. Not applicable.

**13. "The Efficiency Gap in Byte Modeling" (arXiv 2605.12928, 2026)**
- Byte AR 717M reaches zero-shot avg 44.2 vs BPE 46.2 at equal compute; byte masked diffusion is worse (36.8 vs 40.7). Byte-AR needs ~7.9x FLOPs at BPB 1.0; parity (~1e22 FLOPs) is extrapolated. Most useful 2026 small-scale byte result found.
- Source: https://arxiv.org/html/2605.12928v1
- Other 2026 byte papers seen only as search snippets, UNVERIFIED: ByteFlow (arXiv 2603.03583), HAT (arXiv 2603.15953).

## Most promising for 100M (ranked)

1. **Multi-token prediction as an auxiliary loss on an AR model.** Cheap, well-documented, no inference cost, and easy to ablate at 100M in a day. Evidence is at 13B, so the expected gain at 100M is unverified.
2. **Dynamic chunking / hierarchical byte-or-token model (H-Net-style), only as a controlled ablation.** The strongest matched-compute result I found (item 10), but at 0.7-1.6B; the 100M case is open, and the byte-level compute penalty (items 8, 13) argues against pure bytes at this budget.
3. **Masked diffusion only if the corpus is small and repeated.** Items 2-3 support its data-efficiency in that regime, at about 30x-100x the compute. With 30-100B unique-ish tokens on a single 16 GB GPU, the compute cost is likely prohibitive. Use as a fallback if data becomes the constraint.
4. **Energy-based / iterative inference.** The inference-time claim (item 7) is the one idea here aimed at "smartness per parameter" rather than data. Expensive, weakly verified at small scale; worth reading the full EBT paper before ruling out.
5. **Concept-level (LCM-style) prediction.** Not applicable: the encoder is larger than the budget, and the instruction-tuning table does not beat a 1.4B AR model.

## Overhyped or weak evidence

- "Diffusion beats AR" as a general claim. The win is conditional on repeating a small unique corpus and is paid for in compute (items 2-3). The Prabhudesai paper's downstream margins at 100M are a few points near chance; PIQA goes the other way.
- LCM "outperforms same-size LLMs." The table I read does not show that.
- EBT "35% faster pretraining": a misreading. The abstract says scaling rate, and everything is author-reported.
- Byte-level "tokenizer-free is better": gains show up at 8B/robustness/character tasks (BLT, H-Net); at small compute, byte models are behind (items 8, 12, 13).
- LLaDA 2.0 as evidence for diffusion: built from AR checkpoints, not matched data.

## Open questions

- Does MTP's gain at 13B appear at 100M, and at what head count? Needs a direct ablation.
- Is the Prabhudesai 100M advantage robust to tuned AR regularization (dropout, ratio of weight decay)? The paper tested dropout and token masking on AR only briefly, with no levels given.
- What is the compute crossover for Iridium's actual corpus? The question is whether our unique data is scarce (diffusion regime) or compute is (AR regime). That depends on the corpus size, which is not stated.
- Does a 100M H-Net beat a 100M BPE model at matched FLOPs? No published result found.
- Mercury, Dream, and the 2026 ByteFlow / ATDC / H-Net++ numbers: UNVERIFIED, not read in full.
- Energy-based transformers at ≤200M: no independent numbers found.
