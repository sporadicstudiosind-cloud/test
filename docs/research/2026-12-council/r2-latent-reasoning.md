# R2: latent and continuous reasoning

Scope: alternatives to plain chain-of-thought (CoT) for small models, checked against primary sources where possible. "VERIFIED" means I read the number in the paper's HTML or abstract. "UNVERIFIED" means it came from a search excerpt or a secondary source, or I could not find it.

## Findings

**1. Coconut (chain of continuous thought), Hao et al., Meta/UCSD, arXiv 2412.06769**
- Idea: feed the last hidden state back as the next input embedding instead of decoding a word. Continuous thoughts can hold several candidate next steps, which the authors use to argue for breadth-first search.
- Key result (GPT-2 base, Table 1, VERIFIED): GSM8K accuracy CoT 42.9 ± 0.2 at 25.0 tokens; Coconut 34.1 ± 1.5 at 8.2 tokens; No-CoT 16.5; Pause token 16.4; iCoT 30.0 (from Deng et al. 2024). ProsQA: Coconut 97.0 vs CoT 77.5.
- Scale and data: GPT-2 (size not stated in text). GSM8K uses 385,620 synthetic examples, multi-stage curriculum, several epochs per stage.
- Source: https://arxiv.org/html/2412.06769v3
- Confidence: VERIFIED.
- Relevance to 100M: low on math. Coconut is worse than CoT on GSM8K and uses about 3x fewer tokens. The win is on planning tasks (ProsQA), which are not the target.

**2. CODI (self-distillation into continuous CoT), arXiv 2502.21074**
- Idea: one model is both teacher (explicit CoT) and student (continuous thoughts). A distillation loss aligns the hidden state at the answer position between the two.
- Key result (GPT-2 Small, GSM8k-Aug, Table A3 per the HTML): CODI 43.7% vs Coconut 34.1% vs No-CoT-SFT 19.1%. The text says CODI reaches 99% of CoT-SFT accuracy, so CoT-SFT is about 44%. Compression 3.1x. Llama-3.2-1B: CODI reaches 90% of CoT-SFT (UNVERIFIED exact table value; only the β ablation at 51.9% was in the text).
- Scale and data: GPT-2 Small, about 385k GSM8k-Aug samples, 40 epochs, lr 3e-3, about 36 h on one A100 (per the paper's training details).
- Source: https://arxiv.org/html/2502.21074v3
- Confidence: VERIFIED for the GPT-2 numbers. The 43.7 value is in the appendix ablation table; the main-table figure was not located.
- Relevance to 100M: high practical value. It is the best-supported way to get CoT-level GSM8K accuracy at about 3x fewer reasoning tokens for a GPT-2-sized model. It also trains in a single GPU-day, which fits a 16 GB card.

**3. Looped transformers with latent thoughts: LOTUS, Fan, Svete, Lee, arXiv 2606.31779 (June 2026)**
- Idea: a looped (weight-tied, recurrent-depth) transformer with parallel supervision on gold CoT tokens. It is meant to close the gap between latent and explicit CoT.
- Key result (Llama-3.2-3B, GSM8K, VERIFIED from HTML Table 1): explicit CoT 71.5; LOTUS 70.0 ± 0.9; LOTUS + CODI 70.6; CODI alone 60.8; CODI + SIM-CoT 62.3. Out-of-domain average: CoT 62.1 vs LOTUS 63.9. Thought-phase latency down 2.5x to 6.9x (abstract).
- Ablations (VERIFIED): no latent supervision 63.3; per-iteration supervision 68.2; post-loop 70.0. Loops R = 2/3/4/5/6 give 14.6/23.2/52.6/68.1/70.0, so 5 or more loops are needed.
- Scale and data: 3B only. Trains on GSM8k-Aug (385k samples). Token budget not stated (UNVERIFIED). The abstract says existing latent methods lag explicit CoT beyond 1B.
- Source: https://arxiv.org/abs/2606.31779 and https://arxiv.org/html/2606.31779v2
- Confidence: VERIFIED for the numbers above. The contribution bullet "within 11 points" conflicts with the 1.5-point gap in the table; I used the table.
- Relevance to 100M: medium to high in principle. Looping gives depth at no parameter cost, which suits a 100M budget. It still has to be shown at 100M, and the loop count of 5 or more multiplies training compute.

**4. Looped transformers and CoT equivalence, Saunshi et al., Google, arXiv 2502.17416 (ICLR 2025)**
- Idea: CoT is a looped model emitting one thought token per loop. Looped models can emit several latent thoughts per loop.
- Key result (per abstract excerpts, UNVERIFIED beyond the abstract): a k-layer model looped L times nearly matches a kL-layer non-looped model on addition, p-hop induction and math tasks. Looped models have worse perplexity than iso-FLOP non-looped models but do better on reasoning-heavy downstream tasks.
- Scale and data: synthetic tasks and small language models; exact sizes not confirmed.
- Source: https://arxiv.org/abs/2502.17416
- Confidence: UNVERIFIED for specific numbers. The qualitative claims come from the abstract text.
- Relevance to 100M: high as an architectural prior. Trading width for loops is the cleanest fit for a fixed parameter budget. The perplexity cost is the main risk.

**5. Tiny Recursive Model (TRM), Jolicoeur-Martineau, arXiv 2510.04871**
- Idea: one 2-layer network applied recursively with a learned answer state, trained with deep supervision.
- Key result (self-reported): 7M parameters, 45% on ARC-AGI-1, 8% on ARC-AGI-2 (in the same range as the paper's claims). Sudoku-Extreme 55% to 87% and Maze-Hard 75% to 85%, both relative to HRM.
- Source: https://arxiv.org/abs/2510.04871
- Confidence: UNVERIFIED for the ARC figures; they are self-reported and a December 2025 technical note questions whether the gains come from test-time compute and task-specific conditioning. The ARC numbers are not comparable to GSM8K.
- Relevance to 100M: medium. These are non-language tasks. Their main lesson is that recursion plus deep supervision buys a lot on structured search problems.

**6. TinyGSM, Liu et al., Microsoft Research and CMU, arXiv 2312.09241**
- Idea: program-of-thought. The model writes a complete Python program whose output is the answer, trained on synthetic data.
- Key result: 125M model reaches 63.1% on GSM8K (pass@1, main table); a separate table lists 63.3 for the pretrained variant (UNVERIFIED which is canonical, but both are about 63%). The 1.3B model with a verifier reaches 81.5% (title result).
- Data: 12.3M synthetic questions, about 1.8B tokens, generated by GPT-3.5.
- Source: https://arxiv.org/abs/2312.09241
- Confidence: VERIFIED for the 63% level and the data size (search excerpt of arXiv text). The exact decimal is UNVERIFIED.
- Relevance to 100M: highest of the set. It is the strongest small-model math result, it uses an external executor (not latent), and it is cheap to replicate with a few billion tokens of synthetic data. It also shows that the data format matters more than the architecture.

**7. Quiet-STaR, Zelikman et al., arXiv 2403.09629**
- Idea: the LM learns to generate hidden rationales at every token and is trained with REINFORCE-style reward for rationales that improve next-token prediction.
- Key result: zero-shot GSM8K 5.9% to 10.9% on Mistral 7B (intro text, UNVERIFIED against the full paper).
- Scale and data: Mistral 7B, OpenWebMath and C4.
- Source: https://arxiv.org/abs/2403.09629
- Confidence: UNVERIFIED for the numbers.
- Relevance to 100M: low. The per-token rationale cost multiplies training compute, and the gains are small at 7B.

**8. Pause tokens, Goyal et al., arXiv 2310.02226 (ICLR 2024)**
- Idea: learnable pause tokens appended to the input; outputs ignored until the last pause.
- Key result: pre-training with pauses helps; fine-tuning only with pauses is weak. On GSM8K at 1B, the gain is about 1 point (search excerpt, UNVERIFIED). Coconut's own GPT-2 table shows pause tokens at 16.4 vs No-CoT at 16.5 (VERIFIED), so no gain on GSM8K.
- Source: https://arxiv.org/abs/2310.02226
- Confidence: VERIFIED that pauses did not help GSM8K in the Coconut replication setup; UNVERIFIED for the original 1B number.
- Relevance to 100M: low. Filler compute is cheap but has not shown reasoning gains on math.

**9. Stepwise internalization, Deng et al., arXiv 2405.14838**
- Idea: start with explicit CoT and remove one token at a time over training, so the model internalizes the steps.
- Key result: GPT-2 Small reaches near-perfect 9x9 multiplication (search excerpt). GSM8K for GPT-2 not confirmed. A secondary summary says Mistral-7B with this method exceeds 50% on GSM8K with no intermediate steps (UNVERIFIED).
- Source: https://arxiv.org/abs/2405.14838
- Confidence: VERIFIED for the multiplication claim (excerpt); UNVERIFIED for GSM8K.
- Relevance to 100M: medium. The curriculum is simple and cheap, and it is the origin of the iCoT-style baseline that Coconut and CODI compare against.

**10. Diffusion reasoning (LLaDA and follow-ups)**
- Key results are all at 8B and above: LLaDA-8B trained on 2.3T tokens (search excerpt, UNVERIFIED); reasoning gains from RL on the base model (+9.9 points on GSM8K for policy gradients, UNVERIFIED). A March 2026 paper reports plan conditioning gives +11.6 points on LLaDA (UNVERIFIED).
- Source: https://arxiv.org/abs/2502.09992 (LLaDA)
- Confidence: UNVERIFIED for all numbers. I found no sub-1B diffusion reasoning result.
- Relevance to 100M: unknown. Diffusion LMs need far more tokens than autoregressive models at this scale, which is the main concern for a 30-100B token budget.

**11. Token-efficient CoT: Chain of Draft, Xu et al., arXiv 2502.18600**
- Idea: each reasoning step is capped at about five words.
- Key result (Table 1 and Table 6, VERIFIED from HTML): GPT-4o CoT 95.4% at 205 tokens vs CoD 91.1% at 44 tokens. Small models are much worse: Qwen2.5-1.5B CoT 32.5% vs CoD 24.2%; Llama3.2-3B CoT 70.7% vs CoD 52.5%. The authors note the CoD gap is larger in small models.
- Source: https://arxiv.org/html/2502.18600v2
- Confidence: VERIFIED.
- Relevance to 100M: low as a prompt technique, but it is a warning. Compression that works for large models can collapse in small ones, which supports the CODI result (compression learned by distillation rather than by prompting).

**12. Critiques of latent reasoning, 2025-2026**
- Dilgren and Wiegreffe, arXiv 2604.04902 (COLM 2026): on logical reasoning datasets, latent reasoning models often give the same final answer with no latent steps. Gold traces decode from latents in 65-93% of correct cases (abstract, VERIFIED).
- A December 2025 paper argues Coconut latent tokens are placeholders with little reasoning content (UNVERIFIED; from search summary).
- A 2026 study of weak versus strong supervision (arXiv 2602.22441) finds no faithful structured search in latent space (UNVERIFIED; from search summary).
- Confidence: VERIFIED for the abstract of 2604.04902; the others are UNVERIFIED.

**13. Process vs outcome supervision at small scale**
- Math-Shepherd (arXiv 2312.08935, ACL 2024): Mistral-7B GSM8K 77.9 to 84.1 with step-level PPO; reranking gives 89.1 (search excerpt, UNVERIFIED). Tested only at 7B to 70B.
- "Let's Verify Step by Step" (arXiv 2305.20050): process supervision beats outcome supervision on MATH; on GSM8K, Uesato et al. 2022 found the two roughly tied.
- Confidence: VERIFIED for the qualitative result; no sub-7B evidence found.
- Relevance to 100M: low to medium. A process reward model at 100M is unlikely to be reliable.

## Most promising for 100M (ranked)

1. **TinyGSM-style program-of-thought data, plus a CODI-style compressed CoT.** The strongest small-model evidence is TinyGSM (63% at 125M with a Python executor). It is cheap to try with a few billion tokens of synthetic data. CODI is the best-supported way to shrink reasoning chains at GPT-2 size (about 44% at the same accuracy as CoT with 3x compression).
2. **Looped (recurrent-depth) architecture with latent thoughts.** Saunshi et al. and LOTUS both suggest that looping buys reasoning ability at fixed parameters. LOTUS needs 5 or more loops and was only shown at 3B, so this is a bet, not a result. It fits the "maximize smartness per parameter" goal.
3. **Stepwise internalization as a curriculum.** Cheap and simple; the evidence for GSM8K is weak, so treat it as a training trick rather than an architecture.
4. **Process supervision.** Only useful with a reliable verifier. Skip at 100M unless there is a cheap step-labeled dataset.

## Overhyped or weak evidence

- Coconut: its advertised advantage is on planning tasks (ProsQA). On GSM8K it trails CoT by 8.8 points in its own table.
- Pause tokens: no GSM8K gain in the Coconut replication (16.4 vs 16.5 for No-CoT).
- Quiet-STaR: large per-token compute at 7B, with small reported gains.
- TRM: strong ARC results are self-reported and contested, and the task is not language.
- Diffusion LMs: no evidence found below 8B.
- Chain of Draft: good for large models, poor for small ones.
- Latent-reasoning faithfulness: critiques suggest some latent gains come from training, not from extra latent computation.

## Open questions

- Does LOTUS-style looping keep its advantage at 100M, given that the reported loop count is 5 or more?
- What is the token budget of the Coconut and CODI runs? The papers report epochs and samples, not tokens. Converting to a token budget is needed to compare with a 30-100B token plan.
- Has anyone replicated CODI at 1B or above with the Llama-3.2-1B numbers? Only the 90% figure in text was found.
- Does the TinyGSM result transfer beyond GSM8K-style problems?
- Is there a 2026 paper combining looped models with program-of-thought data? Not found.
