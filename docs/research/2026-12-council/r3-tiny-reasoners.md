# R3: tiny recursive reasoners

Scope: HRM, TRM, 2026 follow-ups, older neural algorithmic reasoning, grokking. Every entry says whether the evidence is grid/puzzle or natural language.

## 1. Hierarchical Reasoning Model (HRM), Sapient, 2025
- **Idea:** Two recurrent modules, a slow high-level H and a fast low-level L, iterated in an outer refinement loop with ACT halting and deep supervision. About 27M params, trained on ~1,000 examples, no pretraining, no CoT.
- **Key result:** Sudoku-Extreme near-perfect; 30x30 maze pathfinding solved where CoT methods score 0%. ARC-AGI-1 40.3% (paper, public eval, 2025 v1).
- **Replication (ARC Prize, "The Hidden Drivers of HRM's Performance on ARC-AGI"):** Reproduced on semi-private ARC-AGI-1 at 32%, ARC-AGI-2 ~2%. Ablations found:
  - Same-size transformer swapped into the HRM pipeline came within ~5 points, with no tuning. At 1 outer loop they were on par; the gap only opened with more loops.
  - Outer refinement is the big lever: 1→2 loops +13 pts; 1→8 loops roughly doubled public-eval score.
  - Training only on the 400 eval tasks gives 31% vs 41% with full data. ARC Prize calls HRM "fundamentally" a zero-pretraining test-time-training method.
  - Augmentation: 30 augmentations get within 4% of the 1,000 used.
- **Sources:** https://arxiv.org/abs/2506.21734 ; https://arcprize.org/blog/hrm-analysis
- **Confidence:** VERIFIED for the ARC Prize ablation numbers (primary blog). VERIFIED for the paper's headline setup.
- **Relevance to 100M LM:** Low as a language model. Grid/puzzle only in the paper. The lesson that transfers is that the outer loop and augmentation, not the hierarchy, carry the result.

## 2. Deep supervision and the "hierarchy doesn't matter" critiques
- **Idea:** Compute loss and take an optimizer step after each of up to N_sup segments; carry the detached state forward.
- **Evidence:**
  - Ge, Liao, Poggio, "Hierarchical Reasoning Models: Perspectives and Misconceptions," arXiv 2510.00355. Questions whether the hierarchy matters and whether the one-step gradient approximation matters. They note v1 had errors that were corrected. The abstract gives no numbers.
  - Ren & Liu, "Are Your Reasoning Models Reasoning or Guessing?" arXiv 2601.10679. Argues hierarchy is not the core factor (citing Ge et al. and TRM). Secondary to the above.
  - The claim that deep supervision roughly doubled accuracy over single-step supervision is UNVERIFIED. I found it only in a secondary summary. The ARC Prize post I fetched does not cover deep supervision.
- **Confidence:** Hierarchy-is-not-the-driver: VERIFIED as a multi-source finding. Deep-supervision doubling: UNVERIFIED.
- **Relevance to 100M LM:** Deep supervision is cheap and transfers in principle (it is just multi-step loss). It has no published language result.

## 3. Tiny Recursive Model (TRM), Samsung SAIL Montréal, 2025
- **Idea:** One 2-layer network, a single shared module. Each supervision step does n=6 latent-z updates then one y update. T=3 recursions, with gradients only through the last. Up to N_sup=16 deep-supervision steps with detached latents. Halting head trained with BCE, the continue loss dropped. EMA on weights.
- **Key result (paper, arXiv 2510.04871):** 7M params. Sudoku-Extreme 87.4% (HRM 55.0%, 27M). Maze-Hard 85.3% (HRM 74.5%). ARC-AGI-1 44.6% pass@2 (HRM 40.3%). ARC-AGI-2 7.8% pass@2 (HRM 5.0%).
- **Ablations (Sudoku-Extreme):** 2 layers 87.4% beats 4 layers 79.5%. MLP 87.4% beats self-attention 74.7%. Separate f_H/f_L networks 82.4%. No EMA 79.9%. 1-step gradient 56.5%. T=2,n=2 73.7%.
- **Scale:** About 7M params; trains in about 2 days on 4 GPUs (reported cost under $500).
- **Confidence:** VERIFIED from the paper's text for the numbers above. Independent replication on ARC private sets was pending in coverage I found.
- **Relevance to 100M LM:** The most transferable idea in this group is parameter-sharing plus deep supervision with detached carry-over. The paper contains no language or text experiments; generative tasks are listed as future work. Grid/puzzle only.

## 4. 2026 follow-ups applying HRM ideas to language
- **HRM-Text, arXiv 2605.20613 (May 2026).** Authors: Guan Wang et al. 1B params from scratch, 40B unique tokens (from a 176.5B corpus), about $1,500. Slow and fast recurrent modules with MagicNorm and warmup credit assignment (K 2→5 unrolled steps). Reported: MMLU 60.7, ARC-C 81.9, GSM8K 84.5, MATH 56.2.
  - Matched-FLOP baseline: a 1B Transformer at 0.17T tokens gets MMLU 53.2, ARC-C 74.3 (its Table 1). HRM used 0.06T tokens for the same 1e21 FLOPs. Baseline is weaker than typical and the token budget is unequal.
  - Training data is instruction-response pairs only, loss on the response. Mixed sources including SYNTH, math, and Sudoku-Extreme.
  - No ablation removing the H/L hierarchy. No ablation for MagicNorm or warmup. Authors say factual breadth is more scale-sensitive.
  - Confidence: VERIFIED for the numbers (from the arXiv HTML). The "100-900x fewer tokens" claim is UNVERIFIED against a same-size strong baseline.
  - Relevance: The most direct evidence that recurrence can train at language scale at all, and at a 1B size. Not at 100M.
- **HRM-LM / "Hierarchical vs. Flat Iteration in Shared-Weight Transformers," arXiv 2604.14442 (Apr 2026).** Two-speed shared-weight recurrence (fast every step, slow every T steps). Abstract reports a "sharp empirical gap" between hierarchical and flat iteration, supported by 5-run UniTF (1.2B) comparison. Direction and size of the gap are UNVERIFIED (abstract only).
- **CosmicFish-HRM, arXiv 2605.28919 (May 2026).** 82.8M decoder-only with a hierarchical reasoning module inside a transformer. Aims at adaptive inference depth. Authors say it may trail similar-size transformers on benchmarks. Abstract only; UNVERIFIED numbers.
- **Mechanistic study, arXiv 2609.22197 (Rodrigues & Kang, 2026).** On Sudoku and Maze, solution information concentrates in z_H; low-level states matter much less. I could not read the body text; only the metadata is verified.

## 5. Older neural algorithmic reasoning
- **Neural GPU (Kaiser & Sutskever, 2015), arXiv 1511.08228.** Trained on binary numbers up to 20 bits; reported no errors on much longer inputs, including long multiplication. Grid-like recurrent convolutional computation. VERIFIED from the abstract. Not text.
- **Neural Algorithmic Reasoning (Veličković & Blundell, 2021), arXiv 2105.02761, Patterns opinion piece.** Thesis: train networks to execute algorithms and transfer the learned executor. I did not verify the GNN architecture detail from the abstract. Conceptual, not a result.
- **CLRS-30 (Veličković et al., ICLR/ICML 2022), arXiv 2205.15659.** 30 textbook algorithms with step-by-step hints; OOD test on larger graphs. One reported MPNN number: 96.6% validation vs 45.0% OOD. CLRS-Text exists for LLM evaluation. VERIFIED that the benchmark exists; the 96.6/45.0 number is UNVERIFIED (secondary source).
- **Relevance:** This is the lineage that tests whether a model learns the procedure and not the answer. It has strong length-generalization tests that are cheap to run on a 100M model.

## 6. Grokking
- **Power et al., "Grokking" (2022), arXiv 2201.02177.** Small transformers on small algorithmic datasets generalize long after training accuracy saturates. VERIFIED from abstract. Weight decay not checked from the abstract.
- **Nanda et al., "Progress measures for grokking via mechanistic interpretability" (2023), arXiv 2301.05217.** Modular addition is solved via a Fourier-basis circuit. Transition happens in a "cleanup" phase after the circuit forms. Weight decay is needed in their setup. VERIFIED via search summary; treat as moderately verified.
- **Caveat:** A 2025 ICLR paper and others argue weight decay is not the full story, and grokking has counterexamples without weight decay. Mixed.
- **Relevance to 100M LM:** Grokking is a diagnostic: it says a model can hold the right solution on held-out data well after loss looks converged. It does not show any natural-language gain.

## Most promising for 100M
1. **Outer refinement / iterated computation with a small shared block (TRM-style).** Evidence: the strongest, most controlled ablations (ARC Prize on HRM; TRM's layer and recursion ablations). Cost: at 100M, parameter sharing trades parameters for FLOPs, which is attractive on a 16 GB card. Risk: no language result yet, except HRM-Text at 1B with confounded baselines.
2. **Deep supervision with detached state carry-over.** Cheap, easy to add to any LM training loop, and it is the piece TRM isolates as a key ingredient. Needs a clean LM ablation.
3. **Augmentation and test-time training as a separate budget lever.** ARC Prize shows ~30 augmentations recover most gains. For a language model the analogue is data reuse/rewriting, not per-task TTT. Speculative for LM.
4. **Length-generalization probes from CLRS and Neural GPU lineage** as an evaluation axis, not a training recipe.

## Overhyped or weak evidence
- "HRM beats o3-mini / large LLMs on ARC": the headline 40.3% is public-eval, reached with training on the eval tasks. Semi-private is 32%, and ARC Prize says the hierarchy adds little.
- TRM "beats Gemini 2.5 Pro / o3-mini on ARC": the comparisons are against LLM numbers from different protocols; TRM is pass@2 on a task-specific setup.
- HRM-Text "100-900x fewer tokens": the baseline is a single 1B Transformer, trained on a different token distribution. Matched-FLOP gap is real but no hierarchy ablation exists.
- Deep supervision "doubles accuracy": single secondary source (UNVERIFIED).

## Open questions
- Does any recurrent/shared-weight LM beat a parameter-matched dense transformer at equal FLOPs *and* equal tokens, with a clean ablation of the hierarchy and of deep supervision? HRM-Text and HRM-LM do not yet answer this.
- Does TRM-style recursion scale past 7M on grid tasks, and do its gains survive independent replication on the ARC private sets?
- Does the ARC Prize finding (training on eval tasks dominates) imply HRM-style gains are test-time training, and would they vanish on held-out language data?
- Read the full texts of 2604.14442, 2605.28919, 2609.22197 before relying on their numbers; only abstracts or metadata were checked.
