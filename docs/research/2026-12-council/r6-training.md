# R6: training-side efficiency

Scope: training-side ideas for a ~100M model (Iridium-2), budget ~30-100B tokens. Most numbers below are author-reported; independent replication is noted where found. Confidence: H/M/L.

## Findings

**1. BabyLM challenge (2023-2025): 10M/100M-word tracks**
- Idea: data-limited pretraining with small, developmentally plausible corpora; winners combined architecture tweaks with objectives and curricula.
- Key result: 2023 winner LTG-BERT beat models trained on trillions of words (per the 2025 findings summary). 2024 winner GPT-BERT (hybrid causal+masked LM on LTG-BERT base) won both strict tracks per one secondary source; it beat last year's winner on every benchmark in its own follow-up paper, except LTG-BERT on BLiMP-Supplement by 0.4. 2025 winners named in a search snippet: a diffusion LM (Kosmopoulou et al.), a mixture-of-experts model (Tapaninaho), and an RL-based interactive approach (Martins et al.). Per-benchmark 2025 scores were not retrieved (PDF fetch failed).
- Sources: https://aclanthology.org/2025.babylm-main ; https://arxiv.org/abs/2504.08165 ; https://arxiv.org/pdf/2412.05149 ; https://arxiv.org/pdf/2410.24159
- Confidence: M (winner names from snippets; scores UNVERIFIED).
- Relevance to 100M: High as a recipe source. Strong BabyLM results come from a BERT-style architecture with a hybrid objective, not from exotic scale. Evaluation is on linguistic benchmarks (BLiMP, etc.), which do not fully measure "smart."

**2. TinyStories**
- Idea: train on synthetic, simple-vocabulary stories so tiny models produce coherent English.
- Key result: models under 10M params, or single-block architectures, produce coherent text on the TinyStories distribution. GPT-2 small-class (~125M) models trained on web-like data rarely stay coherent. A 2025 UCSD paper argues readability is not the main driver of coherence ("Readability ≠ Learnability", arXiv 2510.13915) (UNVERIFIED details).
- Source: https://arxiv.org/abs/2305.07759 ; https://arxiv.org/html/2510.13915v1
- Confidence: H for the original result; M for the follow-up.
- Relevance to 100M: Medium. Shows data distribution matters more than parameter count for coherence. Does not show broad knowledge or reasoning, and evaluation was largely GPT-4-graded.

**3. phi-1 / phi-1.5 (textbook-quality synthetic data)**
- Idea: generate "textbook-like" and exercise data with a strong LLM, filter for quality, train small models.
- Key result: phi-1 (1.3B) reports 50.6% pass@1 HumanEval, 55.5% MBPP. phi-1.5 (1.3B) uses ~20B new synthetic tokens plus phi-1's data, and is reported near-SOTA among sub-10B models on commonsense and reasoning benchmarks. The claim that a synthetic-data variant matches a 5x-larger model is UNVERIFIED (it came from a secondary write-up).
- Source: https://arxiv.org/abs/2306.11644 ; https://arxiv.org/abs/2309.05463
- Confidence: M. Results are self-reported and later work showed contamination/benchmark-overlap concerns for phi-style evals (UNVERIFIED in this pass).
- Relevance to 100M: High in principle, but the quality bar depends on a strong teacher generating data, which is the "conventional" path the owner rejected. Synthetic data also raises contamination questions.

**4. Muon (and the token-efficiency line)**
- Idea: orthogonalized momentum updates for matrix parameters instead of Adam-style per-coordinate scaling.
- Key result: Essential AI (arXiv 2505.02222) reports Muon extends the Pareto frontier over AdamW in compute-time and holds data efficiency at large batch. Moonlight (arXiv 2502.16982) reports ~2x compute efficiency vs AdamW in scaling experiments. Several 2026 preprints (SignMuon, Spectral Allocation/SAMuon ~20-24% token efficiency at 124M, Dion3) appeared only as snippets and are UNVERIFIED.
- Sources: https://arxiv.org/abs/2505.02222 ; https://arxiv.org/abs/2502.16982 ; https://arxiv.org/abs/2510.16981 (MuonBP, throughput caveat)
- Confidence: M-H for Muon vs AdamW direction; L for the 2026 numbers.
- Relevance to 100M: High and cheap to adopt. Caveat: MuonBP reports Muon is slower per iteration under model parallelism, which matters less on a single GPU.

**5. NorMuon**
- Idea: add per-neuron adaptive scaling after Muon's orthogonalization, since Muon leaves neuron norms uneven.
- Key result (authors'): ~21.7% better training efficiency than Adam and ~11.3% better than Muon at 1.1B; tested 124M to 5.4B. Accepted to ICML 2026.
- Source: https://arxiv.org/abs/2510.05491
- Confidence: M (author-reported, no independent replication found).
- Relevance to 100M: High. Small-scale ablations are the most relevant to this project.

**6. IMU-1 (2026): sample-efficient small LM recipe**
- Idea: combine QK-Norm, normalized value residuals, LayerNorm scaling, NorMuon, cautious weight decay, WSD schedule.
- Key result: per-component gains are small and come from single runs on a 70M proxy (QK-Norm −0.63% loss; NorMuon −2.88%; combined optimizer+architecture −5.2% on the proxy). Headline claim: "approaches" models trained on 56x more data. The arithmetic does not check out cleanly (parameter count and proxy token count are inconsistent with the stated 430M and 1.4B figures; no seeds or variance). Against SmolLM2-360M, its average is 0.574 vs 0.586.
- Source: https://arxiv.org/abs/2602.02522
- Confidence: L-M. Treat as a recipe checklist, not as evidence.
- Relevance to 100M: High as a checklist of cheap wins, but the headline comparison is weak.

**7. rho-1 / Selective Language Modeling**
- Idea: score tokens with a reference model; train only on tokens with high excess loss.
- Key result: continual pretraining on 15B OpenWebMath: 1B and 7B Rho-1 beat causal-LM baselines by >16% on GSM8K/MATH and reach baseline accuracy up to 10x faster. TinyLlama-1B on 80B general tokens with SLM: +6.8% average across 15 tasks.
- Source: https://arxiv.org/abs/2404.07965 (NeurIPS 2024)
- Confidence: M (author-reported; no independent replication found in this pass).
- Relevance to 100M: High for compute saving if a reference model is available. The reference model costs compute, and the gains were shown mainly on math-heavy continual pretraining.

**8. Data selection: DSIR, quality classifiers, FineWeb-Edu**
- DSIR (importance resampling toward a target distribution): GLUE +2-2.5% over random and heuristic selection, with a small MLM. Top-k variant trails full DSIR by 0.9%. Source: https://arxiv.org/abs/2302.03169. Confidence M.
- FineWeb-Edu (classifier threshold 3 on 0-5 scale): a 1.71B model on 350B tokens; reaches Matrix's MMLU with ~10x fewer tokens. SmolLM2's independent 350B ablation found FineWeb-Edu leads on MMLU/ARC/OBQA while DCLM leads on HellaSwag/CSQA; a 60/40 mix nearly matched FineWeb-Edu on educational benchmarks. Sources: https://arxiv.org/abs/2406.17557 ; https://arxiv.org/abs/2502.02737. Confidence H for the general direction.
- Caveat: a 2026 paper reports a Wikipedia-style rewrite flips the FineWeb-Edu classifier on ~7% of documents (https://arxiv.org/abs/2605.23721). Nemotron-CC found only ~10% of documents score high on both FineWeb-Edu and DCLM classifiers (https://arxiv.org/abs/2412.02595).
- Relevance to 100M: Very high. Quality filtering is cheap and well-replicated at this scale.

**9. Curriculum learning**
- Key result: mixed. Elgaar & Amiri (arXiv 2601.21698, Pythia 14M-410M) find curriculum gains are small and shrink with scale. Zhang et al. (arXiv 2506.11300) find curriculum as a warmup before random sampling gives up to 3.5% sustained gains, and an ablation suggests order matters, not just selection. A "Mind the gap" paper was not found (UNVERIFIED that it exists).
- Source: https://arxiv.org/abs/2601.21698 ; https://arxiv.org/abs/2506.11300
- Confidence: M.
- Relevance to 100M: Medium. Cheap to try, but expect at most a few percent.

**10. Grokking and long training on small data**
- Key result: Power et al. (arXiv 2201.02177) show generalization can appear long after overfitting on small algorithmic datasets; smaller datasets need more optimization. Omnigrok (arXiv 2210.01117) shows the sharp jump is not general and ties it to weight norm and regularization. A 2026 systematic study (arXiv 2603.25009) covers depth, activation and regularization (UNVERIFIED details).
- Confidence: H for the phenomenon on algorithmic tasks; L for transfer to natural-language pretraining.
- Relevance to 100M: Low for general text. Could matter for a structured-reasoning sub-task.

**11. Repeated-data scaling (Muennighoff et al. 2023)**
- Key result: up to 4 epochs over repeated data costs almost nothing versus unique data at fixed compute; returns then diminish toward zero. 400+ models from 10M to 9B params. Downstream results for ≤4 epochs showed no difference.
- Source: https://arxiv.org/abs/2305.16264 (JMLR 2025)
- Confidence: H (large sweep, published).
- Relevance to 100M: Very high. It means 30-100B tokens can be stretched by ~4x with repeats, so data budget is less binding than expected.

**12. Knowledge distillation variants**
- MiniPLM (ICLR 2025): difference sampling on the corpus, using a teacher/reference-model log-prob gap, with an offline teacher, so one pass serves several students. Students of 200M/500M/1.2B, teacher 1.8B. Reported ~2.4x data reduction (from v1 text; check final). Code: https://github.com/thu-coai/MiniPLM. Source: https://arxiv.org/abs/2410.17215. Confidence M.
- Important negative: the MiniPLM paper's earlier version reports that when FLOPs are controlled, logit-level KD methods perform similar or worse than plain pretraining without KD.
- On-policy distillation (Thinking Machines blog, Oct 2025): student samples, teacher scores each token; per-token reverse KL. Reported AIME'24 gap (74.4 vs 67.6 for RL) and compute (1,800 vs 17,920 GPU-h) come from a secondary note and are UNVERIFIED. Reverse KL is mode-seeking; an entropy-aware variant adds forward KL on high-entropy tokens (arXiv 2603.07079).
- Source: https://thinkingmachines.ai/blog/on-policy-distillation/ . Confidence M (mechanism) / L (numbers).
- Relevance to 100M: MiniPLM's offline data-side approach is practical. On-policy distillation is mainly a post-training tool, not a pretraining method at this budget.

## Most promising for 100M (ranked)

1. **Repeated-data training, up to ~4 epochs** (Muennighoff). Best-supported and nearly free; it turns a 30B-token corpus into roughly 100B tokens of effective compute.
2. **Aggressive quality selection (FineWeb-Edu-style classifier, or ensemble of two classifiers)**. Replicated across several labs. Pair with a robustness check, since classifiers can be gamed.
3. **Muon-family optimizer with NorMuon-style normalization**. Plausible 10-20% token efficiency at small scale; verify with a 100M-scale ablation before committing.
4. **MiniPLM-style offline data reweighting from a reference model**. Gets distillation's benefit without extra training-time compute. Its reference-model cost is the main caveat.
5. **BabyLM-style hybrid objective and architecture** (causal + masked, LTG-BERT lineage). Strong on linguistic benchmarks; unclear transfer to knowledge or reasoning.
6. **Curriculum as warmup** (2506.11300-style). Cheap to test, small expected gain.

## Overhyped or weak evidence

- IMU-1's "56x more data" headline: parameter and token counts are internally inconsistent, comparison is against a model with more training tokens, and component gains are single-run fractions of a percent.
- Claims that phi-style synthetic data beats 5x larger models: secondary-sourced, not verified in the paper text; benchmark contamination risk is real.
- On-policy distillation numbers (74.4 vs 67.6; GPU-hour ratio): secondhand.
- NorMuon and 2026 Muon-variant speedups: author-reported, single-lab, no independent replication found.
- Curriculum learning in general: mostly small or null; treat claims of large gains skeptically.
- Grokking as a route to better language models: the evidence comes from algorithmic tasks.
- rho-1's "10x faster" claim: from math-heavy continual pretraining, not from-scratch general pretraining.

## Open questions

- Does the Muon/NorMuon advantage hold at 100M with a 30-100B token budget, and does it hold on a single RX 7800 XT with ROCm (no fused kernels)?
- Does repeated-data (up to 4 epochs) combine cleanly with quality filtering, or do the gains overlap?
- For MiniPLM-style reweighting, is a 100M reference model cheap enough to score the corpus once? Does the gain survive FLOP-matched comparison?
- The BabyLM 2025 per-benchmark scores were not retrieved. The per-track architectures and the exact winners need checking against the findings paper.
- Do any BabyLM-style gains transfer to knowledge-heavy benchmarks (MMLU-type), or only to linguistic probes (BLiMP, EWoK)?
- Are the FineWeb-Edu gains stable against classifier gaming, and do ensembles of classifiers help?
