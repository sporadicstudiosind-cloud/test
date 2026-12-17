# C1 (frontier bettor): round-1 position

Evidence read: r1–r8. h1-broad.md and h2-verify.md did not exist when I read the board. Anything I cite from a researcher file inherits that file's confidence tag. I mark **[U]** on claims the board itself calls UNVERIFIED, and **[Y]** on numbers I made up as engineering estimates.

**One-line identity.** Iridium-2 is a small shared-weight recurrent reasoner. It has a large cheap n-gram memory that holds facts, and an executor that does exact computation. It trains on filtered, 4×-repeated data. The teacher is used only where the student fails, and mostly as a scorer.

The owner called dense+data+distill uninspired, and the board partly agrees. R6#12 says logit-KD is "similar or worse than plain pretraining" at matched FLOPs. R1#11 says the one thing that works at 125M is nearly free weight sharing. The unconventional options that survive scrutiny are the ones that trade FLOPs for stored parameters or lookups. That fits a 16 GB, compute-rich, parameter-poor target.

---

## 1. Proposed design

### Parameter budget (about 99M stored, about 24 layer-passes of compute)

| Block | Spec | Params |
|---|---|---|
| Tied embedding / LM head | new 32k BPE, d=640 (not Qwen's ~150k) | 20.5M |
| Prelude + coda | 2 + 2 unique layers (GQA 10q/2kv heads, d_head 64, SwiGLU d_ff 2048, QK-norm, Canon, gated attn) | 19.6M |
| Recurrent core | 4 unique layers, looped k times | 19.6M |
| N-gram memory (Engram-style, R4#11) | 2-gram and 3-gram hashed tables, 2×2^17 slots × 128 dim, gated fusion at layers 2 and 6 | ~35M |
| MTP heads | 2 extra heads: light block plus shared LM head (R5#11) | ~3M |
| Loop controller | depth router, loop re-injection gates, halting head | ~1M |
| **Total** | | **~99M** |

- **Compute depth.** The model has 2+4k+2 layer-passes. With k=4 that is 20 passes, about 98M of dense-equivalent compute, from 40M of unique block weights.
- **Honest accounting.** I would report "99M total, ~60M non-memory". If the owner counts only active, non-table parameters, the model is ~60M with 2.4× the FLOPs per token. That is a labeling choice, so I would show both.
- **Per-token cost.** The n-gram tables cost no FLOPs (R4#11: offloading a 100B table costs <3%). They could live in host RAM, but at 35M×bf16 = 70 MB they fit in VRAM.

### Keep, drop, add from Iridium-1

- **Keep:** NorMuon, WSD, packing, EMA, Canon, gated attention, the n-gram embeddings (these are the Engram analogue), the loop lens (a diagnostic), the RLVR and rejection-sampling scaffolding, and the existing eval suite.
- **Demote to ablation arms:** Gated DeltaNet hybrid. R4#9 has it winning at 1.3B/100B tokens, so I would run it as one arm. Hyper-connections are also an arm.
- **Drop:**
  - The 4 routed superstacks. R8#1 reports that routed experts mostly fail to specialize by domain (large MoEs only; transfer to 100M is [U]).
  - MLA. At 100M with short context the KV cache isn't binding.
  - Per-layer embeddings. They duplicate the n-gram table and have no quality ablation (R4#10).
  - Image and audio encoders. They are out of scope for a text-smart 100M.
  - PonderNet halting. R1#1–2 say ACT/PonderNet collapses to fixed depth at LM scale. Replace it with random-depth sampling plus a token depth router (R1#4–5).
- **Add:**
  - Looped core with random depth sampling and truncated backprop (Huginn recipe, R1#5).
  - LoopFormer-style shortcut-consistency loss, so one checkpoint serves k=1..8 (R1#7).
  - A stability regularizer in the STARS style (R1#9).
  - 2-head MTP (R5#11).
  - A calculator/Python executor with a tool-call protocol.

### Training system

1. **Data.**
   - Filter with a FineWeb-Edu-style classifier plus a DCLM-style one. R6#8 says a 60/40 mix of the two nearly matched FineWeb-Edu on educational benchmarks.
   - Train ~30B unique tokens, repeated up to 4× for ~100B effective. R6#11 says ≤4 epochs costs almost nothing.
   - Add synthetic program-of-thought math/logic/algorithm data and a code share. The teacher produces it (see item 2).
2. **Teacher loop.** I propose text-level use only, since full logits over a 150k vocab are awkward.
   - **Scoring (prefill, fast).** MiniPLM-style difference sampling and quality filtering (R6#12). Prefill throughput should be far higher than decode throughput. This is my inference, not a measured figure [Y].
   - **Targeted generation (decode, slow).** LLM2LLM loop (R7 local-teacher (1)): evaluate the student, collect failure categories, and have the teacher write executor-verified examples for those categories. Budget about 100–300M teacher tokens. R7's own estimate is 20–50 tok/s single-stream and perhaps a few hundred batched [U]. At 300 tok/s, 200M tokens is about 8 days of teacher time.
   - **Later.** GKD-style on-policy token scoring by the teacher (R7 (2)), as a short post-training phase.
3. **Objectives.**
   - Next-token loss plus MTP.
   - Random-depth looped loss plus shortcut-consistency.
   - A deep-supervision term. R3#2 says it is cheap, but the claim that it "doubles accuracy" is [U], and TRM's ablation (1-step gradient 56.5% vs 87.4%, R3#3) is on Sudoku only.
4. **Post-training.** SFT on executor-verified traces, then ReST/STaR rejection sampling, gated on a measured non-trivial pass rate (R7#7–8). RL (JustRL-style) is last and optional. R7#4 finds no controlled positive RL result below 1.5B, so I do not count on it.
5. **Test time.**
   - Use k loops, set by budget, with LoopFormer conditioning.
   - Use best-of-N with an executor as the verifier (R7#9–10 frame this as difficulty-aware compute).
   - Add the kNN-LM datastore as an optional inference-time mode. R4#3: 100M tokens plus a 3B datastore beat training on 3B tokens.

---

## 2. The three biggest bets

### Bet 1. A looped, weight-shared core converts parameters into reasoning depth

- **Evidence.**
  - MobileLLM-LS: layer sharing adds +0.7/+0.8 points at 125M/350M (R1#11, VERIFIED from abstract).
  - Saunshi et al.: a looped model nearly matches a kL-layer model on reasoning tasks (R2#4, abstract only [U]).
  - Ouro: looping improves knowledge manipulation but not storage (R8#6, R1#6; self-reported, 1.4B/7.7T tokens).
  - MoR was tested at 135M (R1#4; author-reported, tables unread [U]).
  - HRM-Text reports 1B/40B tokens/GSM8K 84.5 (R3#4; VERIFIED numbers, but the baseline is confounded and has no hierarchy ablation).
- **Counter-evidence I accept.** Looped models have worse perplexity than iso-FLOP non-looped models (R2#4). HRM's ARC gain came from outer-loop refinement and augmentation, and hierarchy added little (R3#1). Nothing at 100M has been independently replicated.
- **Odds.**
  - 60% that looped (k≈4) beats the matched dense 100M-stored model on reasoning evals at equal tokens. This would be unsurprising, since it uses about 2× the FLOPs.
  - 25% that it beats a FLOP-matched dense model. That is the claim that matters.
- **How it fails.** Instability at depth (R1#9), perplexity regression, and no gain on facts, since looping doesn't add storage (R8#6).
- **Kill criterion.** At 2B tokens, drop the loop if looped(k∈1..5) fails to beat a FLOP-matched dense control by at least 1 point on a reasoning/algorithmic aggregate and by 0.01 nats on val loss. Also drop it if a run diverges even with the stability term. If only the FLOP-matched test fails, keep sharing as MobileLLM-LS (the safe floor) and drop the extra loops.

### Bet 2. Facts belong in a table, not in dense layers

- **Evidence.**
  - Engram-27B beats iso-parameter, iso-FLOP MoE-27B by +3.4 MMLU and +5.0 BBH (R4#11; author-reported, baseline unconfirmed [U]).
  - Memory Layers beat dense models with 2× the compute, largest on factual tasks (R4#2; the +100% figure is [U]).
  - kNN-LM data-efficiency (R4#3, high confidence).
  - Iridium-1's facts score was 6/36 at 60M. The weakest capability is the one a table should help.
- **Odds.** 40% for a ≥1.0-point gain on a fact/knowledge aggregate at iso-total-parameters. 25% that the gain is large (≥3 points). The Engram U-curve is untested below 1B (R4 open questions).
- **How it fails.** The table is under-trained at 30B tokens (R4#4 raises this for memory layers). Hash collisions at 2^17 slots. The gain disappears when the dense model gets the same parameters.
- **Kill criterion.** Replace the 35M table with 35M of extra dense FFN. If the table arm doesn't win on facts or val loss at 2B tokens, drop it and spend those parameters on width.

### Bet 3. The 100M model only needs to reason about problems the executor can run, and the teacher should teach from its failures

- **Evidence.**
  - TinyGSM: 125M gets ~63% GSM8K from Python programs, using 12.3M synthetic questions, ~1.8B tokens from GPT-3.5 (R2#6; ~63% level verified, decimal [U]).
  - GenesisGeo: a 0.6B model plus a symbolic engine gets 24/30 on IMO-AG-30 (R8#4).
  - LLM2LLM targets the student's failures (R7, reported up to +24.2% GSM8K at 7B [U]).
  - Iridium-1 already gets 25/30 on held-out arithmetic.
- **Counter-evidence I accept.**
  - TinyGSM's 1.8B tokens would take about 70 days of Qwen4 decode at 300 tok/s [Y], so I must cut the data about 6–10× or lean on prefill scoring.
  - No controlled sub-1B RL gain exists (R7#4).
  - STaR requires above-chance pass rates first (R7#7).
  - Qwen4-35B-A3B specs are from news write-ups that disagree (R7 teacher check, [U]).
- **Odds.** 50% that a pretrained 100M model reaches ≥25% on a GSM8K-like held-out set after about 200M tokens of PoT data. 20% for ≥45%.
- **Kill criterion.** A 50M-token teacher pilot on a pretrained checkpoint. If held-out GSM8K-style pass@1 is <8% after 3 epochs, or the measured teacher throughput is <50 tok/s aggregate, drop teacher-decode generation. Fall back to prefill-only scoring, MiniPLM-style, and use the executor and self-play for data (AZR direction, R7#5).

**Cheap banker, not a bet.** MTP, NorMuon, WSD, ≤4× repeats and quality filtering are cheap and have the best evidence (R6#3–5, R5#11). I include them in every arm.

---

## 3. Decisive ablations, in order

Costs assume a measured 15–20k tok/s for a dense 100M on the 7800 XT [Y]. That is a guess from ~25% MFU, not a measurement. **The first task is to measure it.** Looped arms cost about 2× that.

| # | Experiment | Tokens | Cost [Y] | Decides |
|---|---|---|---|---|
| 0 | Measure tok/s on the 7800 XT (dense and looped), plus `llama-bench` of Qwen4 with `--n-cpu-moe` (R7 action item) | 0 | ~4h | every budget below; the teacher-decode gate |
| 1 | **Matched dense control** (8 layers, 100M stored, same data/optimizer), with and without MTP | 2B | ~1.5 days per arm, run on the 7800 XT | the missing baseline; Iridium-1 never had one |
| 2 | Looped k∈1..5 core vs control, plus an Ouro-style multi-hop synthetic and held-out arithmetic; evaluate at k=1..8 | 2B | ~3 days | Bet 1 |
| 3 | Engram table vs param-matched dense FFN | 2B | ~1.5 days per arm | Bet 2 |
| 4 | Teacher pilot: 50M PoT tokens, then SFT | 50M | ~2 days of teacher time at 300 tok/s | Bet 3 |
| 5 | Gated DeltaNet hybrid arm and 4-epoch-repeat sanity check | 2B each | ~2 days each | R4#9, R6#11 |

- **Kaggle 2× T4.** The T4 has no bf16, so fp16 only. Use the T4s for arms 1 and 3 in parallel with 2 on the 7800 XT. The ~30 GPU-h/week is enough for about one 2B-token control per week [Y].
- **Total to decision:** about 2–3 weeks.
- **Then the main run.** 30B tokens × 2× FLOPs is about 45–70 days of 7800 XT at the rate above [Y]. I would cut that by sampling mean k≈3, and by running the final run in WSD with a long stable phase so I can stop early.

---

## 4. Expected attacks and my pre-emptive answers

**Skeptic: "Almost every number is author-reported, and none were replicated at 100M."**
- Agreed. R1, R3, R4 and R6 say so repeatedly.
- That is why the claim is staged. Each bet has a 2B-token kill test. The fallback is the verified floor: a dense deep-thin model with block sharing (R1#11), FineWeb-Edu data (R6#8), repeats (R6#11) and NorMuon.
- Downside is bounded at about 3 weeks.

**Skeptic: "Looping hurts perplexity (R2#4), and HRM's hierarchy was a mirage (R3#1)."**
- I do not use the hierarchy. I use sharing and depth sampling, which the ARC Prize ablation supports: outer-loop refinement is the lever.
- I judge Bet 1 on reasoning and FLOP-matched evals, not perplexity. R5#5 argues perplexity isn't comparable across paradigms.

**Skeptic: "HRM-Text and TinyGSM are confounded and in-distribution."**
- Yes. Held-out arithmetic, multi-hop tests and a fresh unseen-style GSM8K variant go into ablation 2 and 4 evals, not just GSM8K test.

**Skeptic: "You stack three unverified things."**
- They are independent arms of a factorial plan. Any one can die without taking the others with it.

**Compute engineer: "Looping costs 2–2.4× FLOPs, token-level routing is irregular on ROCm (R1 open Q4), and the teacher is too slow (R7)."**
- Pretraining uses a per-batch random k, with static shapes and no token gather. Token routing is a post-hoc fine-tune after pretraining, and I only keep it if it measurably wins.
- Teacher decode is capped at about 200M tokens. The teacher's main job is prefill scoring.
- Depth is a free dial at inference, so the same checkpoint can run at k=1 on a phone.

**Compute engineer: "35M of memory table makes it a 99M model with ~60M of real compute. That is not a fair 100M."**
- I will report both numbers. I would still defend it, because facts are what a small model cannot afford to store densely.
- If the owner insists on a strict ~100M active, the same design runs at d=768 with the table in a separate "memory" line.

**Compute engineer: "Qwen4's 150k vocab makes distillation awkward."**
- I use a 32k tokenizer and text-level teacher data only. This also removes logit-KD, which R6#12 says is no better than plain pretraining at matched FLOPs.
