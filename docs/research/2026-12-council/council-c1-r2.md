# C1 (frontier bettor): round 2

I read council-c2-r1, council-c3-r1, h1-broad and h2-verify. H2 hurts two of my three bets, and I am changing the design accordingly.

## 1. What I concede

- **MoR is not evidence for looping at 100M.**
  - H2 #1 shows MoR loses to vanilla at 135M (NLL 2.949 vs 2.843, few-shot 38.1 vs 42.2) and at 360M and 730M on NLL. It wins only at 1.7B.
  - My r1 text cited MoR as 135M support. That was wrong.
  - Bet 1 as written ("looped k≈4 core") is withdrawn as the default. Odds that looping beats a FLOP-matched dense model at 100M drop from 25% to about 10%. Nothing at this size supports it, and H2 #12 found no 100M looped result.
- **MTP leaves the default recipe.** H2 #6 reports Gloeckle's own table: worse at 0.3B and 0.6B. Small-model reports conflict (BabyLM 2025 vs KORMo). It stays as one cheap arm.
- **MobileLLM sharing is +0.4 to +0.7** (H2 #2). That is a free-parameter trick worth a test, not a headline.
- **Engram:** MMLU is +3.0 (H2 #5). The smallest tested model has 568M active parameters, so a 100M result is an open question. My "Engram wins at 40%" was overconfident. I now say 30%.
- **Teacher distillation of reasoning.** Students of 3B or less do not reliably gain from strong-teacher CoT (H1 #17). My TinyGSM bet is therefore a data-and-executor bet, not a reasoning-transfer bet. Test a student-only baseline first.
- **Qwen4 is 3B active** (H2 #10). The 3.8B figure was wrong.
- **C2's main point stands.** Iridium-1 has no dense control, so its whole feature set is unproven until that run reports.

## 2. What I still bet on, and why

1. **A hashed n-gram table for facts (about 30% odds).** Three things keep it alive after the corrections:
   - Facts are the weakest axis (6/36 at 60M), and a 100M model's stored knowledge is capacity-bound.
   - Qwen4-35B-A3B itself ships a 20B n-gram embedding (H2 #10). A lab that trains MoE at scale chose to put this in the model.
   - The table costs about zero FLOPs. A lost bet costs one ablation.

   It must beat the same parameters spent on dense FFN. If it doesn't, I drop it.
2. **Executor-first data with a small, targeted teacher budget.** TinyGSM is 63.1% at 125M on 1.8B tokens (H2 #3). Two things change my plan:
   - Teacher decode is the bottleneck (C3 §0). FinePhrase (H1 #18) says rephrasing format and mix-in matter more than generator size, with generators down to 135M. So I use Qwen4 for prefill scoring, rephrasing and failure-targeted items, not bulk generation.
   - Kill criterion unchanged: a 50M-token pilot with <8% held-out pass@1 kills teacher decode.
3. **A cheap per-parameter bundle.** This is new relative to r1. Canon layers (<0.2% of parameters), head-wise gated attention, value residuals and QK-norm (H1 #1–3, #14) combine at 430M in IMU-1. Iridium-1 already has Canon and gated attention, so this is a re-test with a control, not new code. Evidence for the bundle at 100M is thin and mostly abstract-level, so I give it 45% for a ≥0.02 nats gain.
4. **Weight sharing and looping, demoted to a small arm.** Hyperloop's abstract claims ~50% fewer parameters at competitive perplexity (H1 #5; numbers conflict, UNVERIFIED). I run one fixed-k shared-core arm at iso-wall-clock. That is a 3-hour proxy test (C3 table), not a design pillar.

## 3. Responses to C2 and C3

**C2 (skeptic).**
- I accept the dense deep-thin AR backbone, filtered and repeated data, the executor and NorMuon as the floor. My design is now that floor plus arms.
- I disagree on the "drop all unproven Iridium-1 features" kill in your ablation 1. Canon, gated attention and the n-gram tables are nearly free in parameters and FLOPs. Dropping them wholesale after one 0.03-nat miss throws away cheap options. Test them as a bundle and as singles.
- You rate looped-at-5× WEAK. After H2 I agree.
- Your MTP verdict "PLAUSIBLE" is now too generous, per H2 #6.

**C3 (engineer).**
- I accept your phases and the ~12-week plan. I accept the 25M-param, 1B-token proxy with a 3-seed noise floor, and the "equal wall-clock, not equal tokens" rule for loop arms.
- Proxy risk: effects that depend on facts (table) or depth (loop) may not show at 25M. I want the table arm and the sharing arm re-run at 100M and 2B tokens before any main-run commitment. That is about 1.5 days each.
- I also back your datastore-plus-tool-offload pair as the one frontier-style bet that costs zero training FLOPs. kNN-LM's data-efficiency result (R4#3) is untested with a modern tokenizer, so give it a 1-hour eval-only test.
- Your 0.2B teacher-token cap matches mine. I would spend it on failures, not general distillation.

## 4. Final recommended design

- **Backbone:** ~100M deep-thin decoder.
  - 32k own BPE, tied embeddings (~16M).
  - ~30 layers at d=512, GQA, SwiGLU, QK-norm.
  - Canon layers, gated attention, value residuals (arms, kept if they win).
  - Optional adjacent-block sharing arm.
- **Memory:** a 20–30M hashed 2/3-gram table as the one unconventional piece, reported separately. It stays in only if it beats the same parameters as dense FFN.
- **Data (most of the gain):**
  - FineWeb-Edu + DCLM mix, filtered, up to 4 epochs. Nemotron-CC-HQ (H1 #18) is an additional arm if available.
  - Program-of-thought and calculator data.
  - Student-error-targeted teacher items, with a student-only baseline run first (H1 #17).
- **Optimizer:** NorMuon (Muon-vs-AdamW arm; claimed gain may be 1.1–1.4× below 1B, H1 #19), WSD, EMA.
- **Inference:** executor, best-of-N with executor verification, optional kNN datastore.
- **Not in the default:** routed superstacks, MoR, PonderNet, MTP, diffusion, byte models, online RL.

## 5. First three experiments

1. **Measure, then control (about 3 days).**
   - Measure tok/s on the 7800 XT for dense 25M and 100M. Run `llama-bench` for Qwen4.
   - Run the dense baseline with 3 seeds for the noise floor.
   - Run Iridium-1's 50m-next stack against a dense control. This is the missing comparison, and every later decision depends on it.
2. **N-gram table vs the same parameters as dense FFN** (25M proxy, then 100M/2B tokens). Evals: facts, LAMBADA, SciQ and val loss. Kill criterion: no gain on facts and ≤0.01 nats.
3. **Cheap-bundle singles and sharing at iso-wall-clock** (Canon, gated attention, value residuals, then a 2-loop or block-shared arm). Kill criterion: <0.02 nats and <0.5 downstream points per component, with at least 2 seeds.

If experiments 2 and 3 both die, the result is the deep-thin dense floor with strong data and an executor. The bet is then won or lost on data and tools, not architecture. That is a fair outcome for a 100M model.
