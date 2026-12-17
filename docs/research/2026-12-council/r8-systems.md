# R8: unconventional systems

Scope: MoE at small scale, modular/merging, neuro-symbolic, JEPA/world models, predictive coding and other brain-inspired learning, small VLMs for video, small agentic models, "smartness per parameter" claims. Search-snippet based; primary papers cited where found. Items marked UNVERIFIED were not checked against the full paper.

## 1. Expert specialization in MoE is weaker than assumed (Iridium-1 relevance)
- **Idea:** Audit whether routed experts specialize by domain.
- **Key result:** "The Illusion of Specialization" (arXiv 2601.03425, ACL 2026) reports a small group of routed experts ("standing committee") takes most routing mass across domains, layers, and budgets, even with shared experts present. A related paper, "The Myth of Expert Specialization in MoEs" (arXiv 2604.09780), reaches a similar conclusion: routing tracks geometry more than domain.
- **Source:** https://arxiv.org/abs/2601.03425 ; https://arxiv.org/abs/2604.09780
- **Confidence:** Medium-high that the effect is real in the audited models; those models are mostly large MoEs, so transfer to 100M is UNVERIFIED.
- **Relevance to 100M:** Direct warning against Iridium-1's assumption that 4 routed superstacks will become domain experts. Fixed or hard domain partitions, or no routing, should be ablated against learned routing.

## 2. MoE scaling laws (does MoE help per total parameter?)
- **Idea:** Fine-grained experts with low activation ratio.
- **Key result:** Krajewski et al. (arXiv 2402.07871) give a granularity scaling law and claim MoE beats dense at a fixed compute budget. Ling team (arXiv 2507.17702) reports a unified efficiency-leverage law, validated with Ling-mini-beta (0.85B active / 17.5B total). Tencent (arXiv 2509.23678) fits five factors over 446 runs. arXiv 2605.11689 argues the optimal active-expert count is scale-dependent, not a fixed ~7. arXiv 2603.13364 reports diminishing returns past an optimal granularity.
- **Source:** https://arxiv.org/abs/2402.07871 ; https://arxiv.org/abs/2507.17702 ; https://arxiv.org/abs/2509.23678
- **Confidence:** Medium. Laws are fit on large models. No small-scale (sub-500M) study found.
- **Relevance to 100M:** MoE pays off mainly in total params per FLOP. At 100M with a 16 GB card, the memory cost of inactive experts is real but small. Expect little gain unless total capacity is the bottleneck. Test: dense 100M vs. MoE with equal active params.

## 3. Model merging and task arithmetic
- **Idea:** Train specialist fine-tunes, then merge weights.
- **Key result:** Surveys (arXiv 2603.09938, 2408.07666) cover task arithmetic, TIES, DARE. A systematic study (arXiv 2511.21437) tested six methods on four open LLMs and sixteen benchmarks: plain task arithmetic was the only method that reliably helped; TIES and interference-aware methods often caused significant drops.
- **Source:** https://arxiv.org/abs/2511.21437 ; https://arxiv.org/abs/2603.09938
- **Confidence:** Medium-high for the negative TIES result (one study).
- **Relevance to 100M:** Cheap to test on Kaggle T4s: train 3 domain fine-tunes from one base, merge with task arithmetic. Useful as a modular option, not a capability multiplier by itself.

## 4. Neuro-symbolic: small model + symbolic solver
- **Idea:** LM proposes steps, a symbolic engine does deduction (AlphaGeometry pattern).
- **Key result:** GenesisGeo (arXiv 2509.21896) pairs a 0.6B Qwen3-based model with a symbolic engine: 24/30 IMO-AG-30 single model, 26/30 ensemble. AlphaGeometry solved 25/30 on the same benchmark. AlphaGeometry2 reports 88% coverage on IMO 2000–2024 geometry (from 66%). A 2025 baselining paper reports a symbolic method at 21/30 (UNVERIFIED for the 27/30 claim, which I could not identify).
- **Source:** https://arxiv.org/abs/2509.21896 ; https://arxiv.org/abs/2502.03544
- **Confidence:** High that the pattern works in geometry; narrow domain.
- **Relevance to 100M:** Strong. The LM's job shrinks to proposing constructions or tool calls, so 100M capacity goes further. Applies to math, code execution, and constraint tasks, not general prose.

## 5. Small recursive / looped reasoners (ARC-type tasks)
- **Idea:** Tiny net, iterated refinement, deep supervision.
- **Key result:** Tiny Recursive Model (arXiv 2510.04871) reports 7M params: 45% ARC-AGI-1, 8% ARC-AGI-2. HRM (arXiv 2506.21734, 27M) reported 40.3% ARC-AGI-1 in v1. ARC Prize's replication found HRM at about 32% ARC-AGI-1 and 2% ARC-AGI-2 on semi-private sets, and attributed most of the gain to outer-loop refinement and augmentation rather than hierarchy. arXiv 2512.11847 argues TRM's gains come from efficiency, task conditioning, and heavy test-time compute.
- **Source:** https://arxiv.org/abs/2510.04871 ; https://arxiv.org/abs/2506.21734 ; https://arcprize.org/blog/hrm-analysis ; https://arxiv.org/abs/2512.11847
- **Confidence:** Low-medium. Headline numbers are contested; the gains are task-specific.
- **Relevance to 100M:** Not a language model recipe. Worth borrowing the test-time-compute and augmentation lessons for reasoning evals only.

## 6. Looped language models (Ouro)
- **Idea:** Reuse weight-tied layers for multiple latent steps.
- **Key result:** Ouro (arXiv 2510.25741, ByteDance) reports 1.4B and 2.6B models matching roughly 4B and 8B standard transformers on most benchmarks. Recurrence does not raise raw knowledge storage (about 2 bits/param either way) but improves multi-hop knowledge manipulation. Authors' claims; I found no independent replication.
- **Source:** https://arxiv.org/abs/2510.25741
- **Confidence:** Medium on the knowledge-vs-manipulation finding; low on the headline parity numbers (self-reported).
- **Relevance to 100M:** Highly relevant to parameter efficiency. Weight sharing trades params for FLOPs, which suits a fixed 16 GB card that is compute-bound. Test: 100M dense vs. 50M core looped 2x.

## 7. JEPA / world models
- **Idea:** Predict embeddings, not tokens; plan in latent space.
- **Key result:** V-JEPA 2 (arXiv 2506.09985) pretrains on internet video, then post-trains an action-conditioned predictor on under 62 hours of unlabeled Droid robot video; zero-shot pick-and-place on Franka arms. Encoder up to 1B params. VL-JEPA (arXiv 2512.10942, ICLR 2026) predicts text embeddings: 1.6B total, 50% fewer trainable params than token-space VLM under matched setup, comparable VQA to InstructBLIP/QwenVL on GQA, TallyQA, POPE.
- **Source:** https://arxiv.org/abs/2506.09985 ; https://arxiv.org/abs/2512.10942 ; https://arxiv.org/abs/2512.24497 (planning follow-up)
- **Confidence:** Medium. Strong results are from Meta with large encoders; the 50% figure is trainable params, not total.
- **Relevance to 100M:** Latent prediction as an auxiliary loss on text is cheap to try. Full JEPA-style LM is unproven. VL-JEPA's decoding-efficiency idea (about 2.85x fewer decodes) is useful for a small model.

## 8. Predictive coding and forward-forward (brain-inspired training)
- **Idea:** Local learning rules instead of backprop.
- **Key result:** μPC (NeurIPS 2025) trains 100+ layer predictive coding nets with Depth-μP, but only on simple classification. ePC (arXiv 2505.20137 line) claims backprop-comparable deep performance. Hebbian Forward-Forward (NeurIPS 2025) matches FF on MNIST/FashionMNIST. Hebbian learning with global direction (ICASSP 2026) narrows the gap on ImageNet. "The Price of Locality" (arXiv 2609.33240) reports FF underperforms BP, including small LM pretraining runs (UNVERIFIED: I did not confirm main results).
- **Source:** https://arxiv.org/abs/2505.20137 ; https://arxiv.org/abs/2609.33240 (UNVERIFIED)
- **Confidence:** High that no local rule matches BP for LM pretraining at any scale I found.
- **Relevance to 100M:** Low. Adds wall-clock cost on GPUs built for backprop. Not recommended for Iridium-2.

## 9. Small VLM for video: SmolVLM2-500M
- **Idea:** Small video-capable VLM on the same architecture family.
- **Key result:** Developer-reported: Video-MME 42.2, MLVU 47.3, MVBench 39.7 (500M); 2.2B scores 52.1 / 55.2 / 46.3; 256M scores 33.7 / 40.6 / 32.7. Third-party OpenVLM leaderboard average 41.8.
- **Source:** https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct ; https://huggingface.co/blog/smolvlm2
- **Confidence:** Medium. Model-card numbers; no independent paper found.
- **Relevance to 100M:** The 500M is 5x the target. Useful as a baseline for what 256M buys on video. A 100M video model would likely be well below these numbers.

## 10. Small agentic models: AgentFloor
- **Idea:** Benchmark how far small open-weight models get on tool use.
- **Key result:** AgentFloor (arXiv 2605.00334, May 2026): 30 tasks across six tiers (A0 to E) with deterministic abstract tools; 16 open-weight models from 0.27B to 32B plus GPT-5, 16,542 runs. Best open model (gemma4:26b) statistically equivalent to GPT-5 in aggregate. Sub-5B models clear 80% reliability on the simplest tiers. The frontier gap is in long-horizon planning. A plan/execute/submit prompt hurt performance across models.
- **Source:** https://arxiv.org/abs/2605.00334
- **Confidence:** Medium. Abstract tools only; no live APIs; secondary summaries overstate it.
- **Relevance to 100M:** Good eval template. Expect 100M to be useful on A0–B tiers only. Also: AgenticQwen (arXiv 2604.21590) and "Mock Worlds" (arXiv 2601.22511) describe small-agent training with synthetic tasks.

## 11. Parameter-efficiency claims of 2025–2026 (general)
- VL-JEPA, Ouro, TRM, and HRM above are the main ones. Most are self-reported or narrow-benchmark.

## Most promising for 100M (ranked)
1. **Neuro-symbolic offload (item 4).** Best evidence that a 0.6B model plus a solver matches older systems. At 100M, offloading arithmetic, code execution, and constraint checking frees capacity. Test: 100M with a Python/calc tool vs. without, on math and code.
2. **Looped / weight-shared depth (item 6).** Directly targets the 16 GB, compute-bound constraint. Test equal-FLOP dense vs. looped.
3. **Latent-prediction auxiliary loss (item 7).** Cheap to add to the training loss; evidence is from vision, text transfer UNVERIFIED. Test as a small add-on ablation.
4. **Model merging via task arithmetic (item 3).** Cheap domain modularity on T4s; test against a single model trained on the same data.
5. **MoE (item 2) only as a param-count ablation.** Keep if it wins at matched active FLOPs; drop the expert-specialization premise (item 1).

## Overhyped or weak evidence
- Routed "domain experts" as an architectural goal (item 1 undercuts it).
- TRM / HRM ARC headline numbers: replication and critiques reduce them to task-specific gains (item 5).
- Ouro "outperforms 8B" framing: paper says "matches" on most benchmarks; self-reported (item 6).
- Predictive coding and Forward-Forward as LM training: no evidence at LM scale (item 8).
- AgentFloor "small models do 80% of agent work": abstract-tool benchmark; aggregate, not reliability (item 10).
- 27/30 geometry claim: unidentified method, UNVERIFIED.

## Open questions
- Does MoE beat dense at 100M active-matched? No small-scale study found.
- Does latent JEPA loss transfer from video to text at 100M? UNVERIFIED.
- Does looped depth at 100M keep knowledge manipulation gains, given Ouro's claims are self-reported?
- Does task-arithmetic merging still work when the base is trained on only ~30–100B tokens?
- Which parts of AgentFloor's tiers map to real tool environments at 100M?
