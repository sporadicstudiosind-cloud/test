# R7: RL and test-time scaling

Scope: RL, self-improvement, test-time scaling and local teacher loops for small models, judged for a ~100M Iridium-2. Most numbers are self-reported by authors; I did not re-run any experiment. VERIFIED means I read it in a primary abstract or paper page in this session; UNVERIFIED means it came from a search snippet, a secondary source or a student report.

## Findings

**1. JustRL (THUNLP, Dec 2025): single-stage RL, fixed hyperparameters**
- Idea: one stage, fixed hyperparameters, entropy control; no curriculum.
- Key result: on DeepSeek-R1-Distill-Qwen-1.5B, average 54.87 over nine math benchmarks vs 53.08 for ProRL-V2 (authors' table). Authors claim about half of ProRL-V2's compute. Tag: UNVERIFIED (search snippets of authors' own pages).
- Source: https://arxiv.org/abs/2512.16649 ; https://github.com/thunlp/justrl
- Confidence: medium. Self-reported, 1.5B only, math only.
- Relevance to 100M: the recipe (simple, stable, entropy-controlled) is worth copying; the scale is 15× too big.

**2. One-shot RLVR (Wang et al., NeurIPS 2025)**
- Idea: RLVR on one selected math problem.
- Key result: Qwen2.5-Math-1.5B, MATH500 36.0%→73.6%, of which the paper attributes 8.6 points to format correction. One example ≈ a 1.2k-problem subset (35.7% vs 35.9% average). Training accuracy on the single example reaches ~100% while test accuracy keeps rising; entropy loss matters. Tag: UNVERIFIED (snippet).
- Source: https://arxiv.org/html/2504.20571v3 ; https://github.com/ypwang61/One-Shot-RLVR
- Confidence: medium-high that the effect is real on a math-pretrained base; low that it teaches reasoning rather than eliciting it.
- Relevance to 100M: a cheap elicitation check. A 100M model with no math pretraining will probably not show it.

**3. EvoLM (Qi et al., NeurIPS 2025): 1B/4B suite, PPO with binary reward**
- Idea: 100+ models trained from scratch through pretraining, continued pretraining, SFT and RL, to find where gains come from.
- Key result: 1B and 4B models trained on 320B tokens are competitive with TinyLlama-1B and Qwen1.5-4B. Findings: diminishing returns from extra pretraining and post-training; continued pretraining bridges to post-training. Tag: UNVERIFIED (snippet).
- Source: https://arxiv.org/abs/2506.16029
- Confidence: medium. Controlled study, but no clear RL-specific gain is highlighted.
- Relevance to 100M: methodologically useful (ablate each stage). It does not show RL gains at 100M.

**4. RL below 1B: evidence is thin**
- Dang & Ngo (arXiv 2503.16219): DeepSeek-R1-Distill-Qwen-1.5B, 7k examples, $42, AMC23 63%→80%, AIME24 46.7% (authors). A Hugging Face reviewer questioned checkpoint selection. Tag: UNVERIFIED.
- Zhuang et al. (arXiv 2506.13404): 0.5B study comparing SFT, RL and distillation on GSM8K. The specific numbers were not confirmed. Tag: UNVERIFIED.
- MobileLLM-R1 (arXiv 2509.24945), VERIFIED from abstract: sub-1B reasoner, 950M, AIME 15.5 vs 0.6 for OLMo-2-1.48B and 0.3 for SmolLM-2-1.7B. The abstract does not say whether RL helped. A snippet from a related source (UNVERIFIED) reports SFT on distilled data beating direct RL at small scale (GSM8K 74.0 vs 57.0).
- Course projects on Qwen2.5-0.5B Countdown (UNVERIFIED, small evals): base pass@1 ~32%; many all-fail groups give zero GRPO advantage; SFT warm-start needed.
- Confidence: low-medium. Consistent failure mode: no signal from all-wrong groups, plus instability. No controlled sub-500M GRPO result found.
- Relevance to 100M: the central risk. Online RL needs the policy to sometimes get the right answer; at 100M that rarely happens on hard tasks.

**5. Absolute Zero Reasoner (AZR, NeurIPS 2025): self-play with a code executor**
- Idea: one model proposes tasks (abduction, deduction, induction over code) and solves them; the executor verifies both sides. No human data.
- Key result: authors report SOTA on coding and math among zero-data models, and code self-play transfers to math (+10.9 and +15.2 math average for AZR-Base-7B and AZR-Coder-7B vs 0.65 for expert-code RLVR; v1 numbers). Checkpoints at 3B, 7B, 14B. Tag: VERIFIED that the paper exists with this claim in its abstract; the transfer figures are UNVERIFIED.
- Source: https://arxiv.org/abs/2505.03335 ; https://github.com/LeapLabTHU/Absolute-Zero-Reasoner
- Confidence: medium on direction, low on the size of transfer.
- Relevance to 100M: high in spirit. A procedurally generated, executor-verified curriculum needs no data bill. Open question: can a 100M model propose tasks it can also solve?

**6. Language Self-Play (LSP, ICLR 2026)**
- Idea: one model as challenger (writes instructions) and solver; a reward model judges when no verifier exists.
- Key result: Llama-3.2-3B-Instruct improves on instruction following, math and code (authors). Ceiling is set by reward-model judgment. Tag: UNVERIFIED.
- Source: https://iclr.cc/virtual/2026/poster/10018625 ; https://arxiv.org/pdf/2509.07414
- Relevance to 100M: medium-low. A self-judged reward at 100M would be weak.

**7. STaR (Zelikman et al., NeurIPS 2022)**
- Idea: sample rationales, keep those reaching the right answer, fine-tune, repeat; add rationalization given the answer.
- Key result: secondary sources report GPT-J with STaR at ~72.5% on CommonsenseQA, close to a 30× larger fine-tuned GPT-3 (73.0%). Tag: UNVERIFIED against the paper. The paper reportedly says GPT-2 could not bootstrap from few-shot reasoning even on arithmetic (UNVERIFIED).
- Source: https://arxiv.org/abs/2203.14465
- Relevance to 100M: very high as a cheap loop, but the base needs above-chance reasoning first.

**8. ReST / ReST-EM**
- Idea: grow-and-improve loop: sample from the policy, filter by reward, fine-tune offline, repeat.
- Key result: original ReST reports gains on machine translation with strong reward models; ReST-EM applies it to math and code. Tag: UNVERIFIED (snippets).
- Source: https://arxiv.org/abs/2308.08998
- Relevance to 100M: high in practice. Rejection-sampled self-training is cheap and avoids the zero-advantage problem of online RL.

**9. Compute-optimal test-time scaling (Liu et al., ICLR 2025, arXiv 2502.06703)**
- Idea: choose the test-time strategy per problem difficulty, guided by a PRM.
- Key result: authors report Llama-3.2-3B with compute-optimal TTS beats Llama-3.1-405B on MATH-500 and AIME24; a 1B model reportedly beats 405B on MATH-500. Math only; depends on policy, PRM and difficulty. Tag: UNVERIFIED (snippet).
- Source: https://arxiv.org/abs/2502.06703
- Confidence: medium.
- Relevance to 100M: high in principle, but the policy's pass rate on target tasks must be non-trivial.

**10. Snell et al. (ICLR 2025, arXiv 2408.03314)**
- Idea: difficulty-aware allocation across revision and verifier-guided search.
- Key result: authors report >4× efficiency over best-of-N on MATH; on problems where a smaller model has non-trivial success, test-time compute beats a 14× larger model (their PaLM 2 setup). Hardest problems remain hard for all methods. Tag: UNVERIFIED (snippet).
- Source: https://arxiv.org/abs/2408.03314
- Relevance to 100M: best framing for inference: difficulty-aware compute, not raw size.

**11. rStar-Math (Guan et al., ICML 2025)**
- Idea: small policy plus process preference model guide MCTS; search traces become training data; four self-evolution rounds.
- Key result: Qwen2.5-Math-7B MATH 58.8%→90.0%; AIME 53.3% (8/15) (authors). No independent replication found. Tag: UNVERIFIED.
- Source: https://arxiv.org/html/2501.04519v1 ; https://icml.cc/virtual/2025/poster/46400
- Relevance to 100M: the search-then-train loop transfers; runtime search at 100M is not worth it.

**12. Small verifiers (2025–2026)**
- ThinkPRM (2025 preprint): long-CoT verifier trained on 8K process labels, reportedly beating discriminative PRMs trained on ~100× more data (UNVERIFIED).
- GenPRM (AAAI 2026): 1.5B generative PRM reportedly beats GPT-4o on ProcessBench (UNVERIFIED, abstract snippet).
- ACL 2026 Findings: reasoning evaluators with Best-of-8 beat ORM/PRM Best-of-64 by 4.3–6.6% at fixed compute (UNVERIFIED).
- Sources: https://arxiv.org/html/2504.16828v4 ; https://aclanthology.org/2026.findings-acl.2102.pdf
- Relevance to 100M: medium-high. A small generative verifier that spends extra tokens may be the cheapest verifier quality.

## Local teacher loop (added per scope update)

**Teacher model check.** Qwen4-35B-A3B exists per several news write-ups dated 2026-12-04: Apache 2.0, MoE, multimodal, 1M context, GGUF available. Active parameters are reported as 3B in most outlets but as 3.8B in one (with 2B MTP head); total as 35B main or 57B on Hub. Tag: UNVERIFIED on the specs; check the official model card before sizing. Sources: https://technode.com/2026/12/04/alibaba-opens-qwen4-35b-a3b-with-multimodal-input-and-million-token-context/ ; https://www.marktechpost.com/2026/12/04/alibaba-qwen4-35b-a3b-open-weight-moe-1m-context/

**(1) Student-error-driven synthetic data.**
- LLM2LLM (Lee et al., Findings ACL 2024, arXiv 2403.15042). Idea: fine-tune student on seed data, find the examples it gets wrong, have a teacher write new examples aligned to those failures, add them, repeat. Teacher only needs reasoning ability, not size. Prompts use seed data only, to avoid degradation from earlier synthetic errors. Key result: Llama-2-7B, low-data regime, up to +24.2% on GSM8K over regular fine-tuning (authors). Tag: UNVERIFIED (snippet). Relevance: high; directly the "student failures drive the next teacher output" loop.
- Self-Instruct, Evol-Instruct, Orca (arXiv 2306.02707) are the standard synthetic-instruction recipes. Orca's 13B result is reported as ~95% of ChatGPT quality on open-ended generation by GPT-4 judging (UNVERIFIED). I found no 1.3B Orca result, so do not assume one.
- Phi-1 (arXiv 2306.11644), VERIFIED from abstract search: 1.3B model, 50.6% HumanEval pass@1 and 55.5% MBPP, trained on ~7B "textbook-quality" tokens plus ~1B synthetic textbook tokens from GPT-3.5 and fine-tuning on <200M tokens. Highly relevant for a 100M model: filtered data plus teacher synthesis gives big gains at small scale. Caveat: the authors withheld some generation details.

**(2) Teacher as on-policy supervisor.**
- GKD (Agarwal et al., ICLR 2024, arXiv 2306.13649). Idea: sample from the student, have the teacher score each token, mix with fixed data (λ controls the on-policy fraction), and optionally use reverse or JS-style divergences. Key result: outperforms standard distillation on summarization, translation and arithmetic; +2% BBH and +1% MMLU task-agnostic (authors). Tag: UNVERIFIED on numbers; method description consistent across sources. Relevance: high. It fixes the train-test mismatch, which matters most for small students that drift from the teacher's distribution.

**(3) Teacher as verifier or reward model.** Covered by items 9–12 and by the PRM sources. Use the local teacher as a judge only where no executor exists. LSP (item 6) shows the ceiling is the judge's quality, so a 35B-A3B judge may be a real upgrade over a 100M self-judge.

**(4) Can the student self-improve after distillation (STaR-style)?** Plausible: rejection-sampling from the distilled student on verifiable tasks, then retrain (ReST / STaR). The STaR caveat applies: the distilled student must already have above-chance pass rates on the target tasks. No controlled source found on whether a 100M student gains after distillation from a 3B-active teacher. UNVERIFIED as a question; test directly.

**(5) Tokens needed for real gains at small student sizes.** No verified number found. Anchors: Phi-1 used ~8B tokens total (of which ~1B synthetic) to reach 1.3B-scale coding results. LLM2LLM used a small seed set plus several rounds of teacher synthesis. My estimate: a 100M student needs on the order of 1–10B teacher-written tokens for a meaningful gain on a narrow verifiable domain; this is a planning guess, UNVERIFIED.

**Throughput estimate (rough, UNVERIFIED).** I found no measured tok/s for an RX 7800 XT on a MoE with partial offload. Reference points: the RX 7800 XT has ~624 GB/s VRAM bandwidth (spec, not searched); the 35B model at Q4 is ~20 GB, so it does not fit in 16 GB; expert weights would sit in system RAM and dual-channel DDR5 bandwidth (~60–90 GB/s) limits each decode step. With ~3B active parameters at Q4 (~1.5–2 GB read per token), a single stream might reach very roughly 20–50 tok/s. Batched generation (llama.cpp server with parallel slots, or vLLM on ROCm) raises aggregate throughput, plausibly to several hundred tok/s, but this is unmeasured.
- At 50 tok/s single stream: 100M tokens ≈ 3.5 weeks; 1B tokens ≈ 9 months. Not feasible.
- At 500 tok/s aggregate batched: 100M ≈ 2.3 days; 1B ≈ 23 days.
- Action: run `llama-bench` on the 7800 XT with `--n-cpu-moe` / `-ngl` sweeps, and compare llama.cpp ROCm vs Vulkan. Sources for backend differences: https://github.com/ggml-org/llama.cpp/discussions/15021 ; https://github.com/ggml-org/llama.cpp/discussions/19890 (reports on other RDNA cards; not a 7800 XT result).

## Most promising for 100M (ranked)

1. **Teacher-driven, student-error-targeted data (LLM2LLM) plus on-policy distillation (GKD)** for the local teacher loop. Best fit for a 100M student with a 3B-active teacher, and it avoids the zero-advantage problem of online RL. Budget: 1–10B teacher tokens, which is the bottleneck (see throughput).
2. **Rejection-sampled self-training (ReST / STaR) on verifiable tasks**, run after distillation. Cheap; gate on above-chance pass rates.
3. **Absolute Zero–style self-play with an executor** for code and math, if the 100M base can solve its own proposals. Measure proposal-solve rate early.
4. **Compute-optimal test-time scaling with a small generative verifier**, applied only where pass@k is non-trivial.
5. **Search-based data generation (rStar-Math style)** offline as a teacher of traces. Expensive upfront; amortized.
6. **JustRL-style RL polish** only after SFT and rejection sampling. Do not start RL from a raw base.

## Overhyped or weak evidence

- "1B beats 405B": math-only, PRM-dependent, same-family; an upper bound on test-time gains, not a size law.
- One-shot RLVR's 36%→73.6%: about half is format correction; math-pretrained base.
- RL at sub-1B: no controlled positive result found; anecdotes are failures. Assume RL fails at 100M unless shown otherwise.
- rStar-Math, JustRL and Dang & Ngo: self-reported, no independent replication found, math-specialized bases of 1.5–7B.
- Absolute Zero transfer figures: v1 numbers; smallest released size is 3B.
- Qwen4-35B-A3B specs: come from news write-ups that disagree on active and total size.
- LSP and self-judged self-play: ceiling is judge quality, weak at 100M.

## Open questions

- Smallest size with a real RL gain on general (not math-specialized) tasks: none found below 1.5B.
- Does code-based self-play transfer to a 100M model, or does it need a knowledge base first?
- Does a 100M student gain after distillation from a 3B-active teacher, and does a second STaR round add anything?
- Tokens-to-gain curve at 100M for teacher-generated data: no verified source found.
- Real tok/s for Qwen4-35B-A3B on the 7800 XT with partial offload, single and batched: needs measurement.
- Do the 2026 self-play and PRM papers report results below 1B? Not found in this pass.
