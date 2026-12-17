# C3 round 1: compute-feasibility engineer

Labels: **[B:rN]** = claim from board file rN. **[E]** = my estimate, unmeasured. **[C]** = read in the codebase (`iridium/presets.py`, `docs/iridium-50m.md`, `docs/gpu.md`).

## 0. Budget arithmetic [E]

- Dense training costs ~6·N·tokens FLOPs, plus attention. For N=100M that is ~6e8 FLOPs/token.
- At the assumed 20 TFLOP/s achieved on the 7800 XT, the ceiling is ~33k tok/s. ROCm, small kernels and no fused attention likely give 15-25k tok/s. This is the first number to measure.
- 30B tokens then takes 14-23 days of continuous 7800 XT time. 100B takes 46-77 days. So **30-60B tokens is the real ceiling**, and r6's "4 epochs of ~15-25B unique" fits [B:r6].
- Kaggle: Iridium-1 measured ~11k tok/s at 60M on both T4s [C: gpu.md says ~9.8k]. At 100M that is ~6-7k tok/s. 30 GPU-h/week is under 1B tokens/week. Kaggle is for proxy ablations and evals, not the main run.
- Every extra loop or recursion multiplies compute. A 2x-looped model gets half the tokens per hour. Looping only pays if it beats dense at equal wall-clock, not equal tokens.
- **Teacher is the real bottleneck [E].** Qwen4-35B-A3B on a 16 GB card needs expert offload to system RAM. Batched throughput of 100-300 tok/s gives 0.3-1B teacher tokens/month, and it **time-slices the GPU against training**. r7 flags the throughput as unmeasured and the spec as disputed [B:r7]. Budget ≤0.3B teacher tokens in total, aimed at where the student fails. Do not plan around billions.
- Logit distillation is out. The teacher vocab (~150k) differs from the 16k student vocab [C], so only text-level distillation is possible.

## 1. Cost table

Overhead is relative to a dense baseline at equal tokens. Proxy cost is for one 25M-param, 1B-token run: 6·25e6·1e9 = 1.5e17 FLOPs, **~3h on the 7800 XT at 15 TFLOP/s** [E], or ~10h on both T4s.

| Idea | Train overhead | Memory | Effort here | Proxy test | Evidence |
|---|---|---|---|---|---|
| Dense deep-thin baseline (MobileLLM-style) | 0 | base | exists (superstacks n_stacks=1 is the `-control-dense` preset [C]) | 3h | 125M +2.7% over prior SOTA [B:r1 #11] |
| MobileLLM block sharing, adjacent blocks | ~0 params, 0 FLOPs; sharing alone is ~free | -params | small (tie weights) | 3h | LS variant +0.7% at 125M [B:r1 #11] |
| Fixed 2-loop shared core (no routing) | 2x FLOPs on looped part | activations 2x unless checkpointed | exists (ponder loops [C]; set `loop_probs` fixed) | 6h | Saunshi: worse ppl, better reasoning [B:r2 #4]; MoR self-reported at 135M [B:r1 #4] |
| Token-level routed depth (MoR/MoD) | gather/scatter; may erase FLOP savings on ROCm | small | exists partly (router); XLA-unfriendly [C] | 4h | no replication [B:r1] |
| Routed domain superstacks (current 50m-next) | router + 4 stacks | 40.9M params [C] | exists | n/a | "no study below 100M"; 2601.03425 says no real specialization [C comment, B:r8 #1]. **No matched dense control run exists.** |
| MTP aux heads (2-4) | +5-10% | +small | small head change | 3h | 13B evidence only [B:r5] |
| NorMuon optimizer | ~0 | ~0 | exists | 3h | author-reported 10-20% [B:r6] |
| Repeated data to 4 epochs + quality filter | 0 | 0 | exists (prepare pipeline) | 3h | Muennighoff, replicated filters [B:r6] |
| Engram/n-gram embedding tables (hash, no FLOPs) | ~0, lookup cost | +tables (CPU-offloadable) | exists (`ngram_table_size` [C]) | 3h | author-reported, unreplicated [B:r4] |
| Per-layer embeddings (PLE) | 0 | +params | exists [C] | 3h | accounting trick, weak quality evidence [B:r4] |
| kNN-LM datastore at inference | 0 train; CPU search at inference | RAM/disk | new module (small, FAISS-free brute force on a few 10M entries) | 1h (eval-only, reuse checkpoint) | datastore beats 3x more training tokens [B:r4]; untested at modern tokenizer |
| Tool offload (Python/calc) | 0 | 0 | partial (`code_exec`, tools docs [C]) | 3h | 0.6B + solver matches older systems [B:r8 #4]; TinyGSM 125M = 63% GSM8K with executor [B:r2 #6] |
| Teacher targeted data (LLM2LLM-style) | teacher GPU time | none | new loop script; Ollama client | 1 round on 25M proxy: ~8h teacher | best-fit teacher use [B:r7] |
| Gated DeltaNet backbone | +10-30% [E] | smaller KV | exists [C] | 4h | reproducible at 1.3B [B:r4] |
| Diffusion LM | 30-100x compute [B:r5] | n/a | new | skip | only wins on repeated small data [B:r5] |
| Latent/continuous CoT (Coconut/CODI) | extra stages | 0 | new | skip for now | Coconut worse than CoT on GSM8K [B:r2 #1]; CODI GPT-2 ≈44% [B:r2 #2] |
| RL at 100M | high | high | scaffolding exists | skip | no positive result below 1.5B [B:r7] |

## 2. Proposed design and phased plan

**Design ("Iridium-2 / flat"):** a ~100M dense deep-thin decoder with these parts. Everything marked "exists" is in the codebase already.

- Backbone: ~28-32 narrow layers. Adjacent-block weight sharing gives ~65-70M unique body params. Sharing is the cheap, documented gain [B:r1 #11].
- Canon layers, gated attention, NorMuon, WSD, EMA [C, all exist].
- MTP auxiliary head (2 heads), training only, no inference cost.
- A ~20-30M hashed n-gram/Engram table plus 16k embeddings. It adds no FLOPs and is moveable to CPU.
- **Optional 2-loop shared core is an ablation, not the default.** It stays in only if it wins at equal wall-clock.
- Drop the four routed superstacks as the default. They have no matched control, rest on a disputed premise [B:r8], and are the XLA problem. Keep them as a *measured* arm of the ablation.
- Inference: tool offload (Python executor for arithmetic and code), optional kNN datastore, and majority-vote over 4-8 samples (cheap at 100M).

**Phases (7800 XT = "G", Kaggle = "K"):**

| Phase | Time | Hardware | Student tokens | Teacher tokens | Content |
|---|---|---|---|---|---|
| 0. Measure | 3 days | G | 0.05B | 0 | Measure tok/s at 25M and 100M; measure Qwen4 tok/s (single and batched, offload settings). Everything below rescales from these two numbers. |
| 1. Ablations | weeks 1-4 | G (70%), K (30%) | ~25-40 × 1B proxy runs | 0.02B | Section 3. Pick the recipe. |
| 2. Data | weeks 2-5, overlapped | CPU VMs | 0 | 0.1B | Quality-filter corpus; build TinyGSM-style program-of-thought and tool-use sets. Teacher gen runs on G in idle slots. |
| 3. Main run | weeks 5-9 | G, mostly exclusive | **30-40B (about 4 epochs over ~8-10B unique)** | 0 | WSD stable phase on the winning recipe. ~20-25 days at 20k tok/s [E]. |
| 4. Teacher loop | weeks 9-10 | G split with teacher | decay phase 3-5B | **0.15-0.25B** | Evaluate checkpoint, generate teacher data aimed at failures (LLM2LLM [B:r7]), mix into the WSD decay. |
| 5. SFT + rejection sampling | week 11 | G | 0.3B | student self-samples | ReST/STaR on verifiable code/math with an executor [B:r7]; no RL. |
| 6. Eval | week 12 | G, K | n/a | judge only | Full battery plus one dense control. |

Total about 12 weeks. If Phase 0 shows <10k tok/s, cut the main run to 20B and say so.

## 3. Proxy ablation protocol

- **Size:** 25M non-embedding params, same depth/width ratio as the target. Not 50M, because 3h versus 6h per run is the entire throughput budget.
- **Tokens:** 1B, WSD with a 20% decay. Runs this short measure early-training efficiency, so they can mislead for late-phase effects. Confirm the top 2 recipes at 3B.
- **Seeds:** a baseline measures noise first: 3 seeds of dense baseline (9h). Anything within about 2 noise-sigma is a tie. One seed for screening, 2 more seeds for any arm that advances.
- **Metrics:** held-out bits-per-byte (primary, tokenizer-independent), plus a fixed 5-task zero-shot set (facts, arithmetic, code, a cloze set, agent tasks) at 1B. The existing battery is too small at 36 facts / 2 code to resolve differences at 25M, so expand it to ≥200 items per axis before ablations start.
- **Capacity:** ~720 GPU-h/month on G. Giving 70% = 500h, 3h per run, 1.5x average overhead for loop arms → **~100 runs of raw capacity; with seeds, confirmation runs and failures, plan on ~35 distinct ablations in a month.** Kaggle adds ~120 GPU-h/month ≈ 10 runs at 1B on 25M. [E]
- **Order (cheapest and most informative first):** (1) dense baseline ×3 seeds; (2) the existing 50m-next routed vs random vs dense controls, which closes the "no matched control" gap; (3) sharing; (4) MTP; (5) n-gram table; (6) 2-loop; (7) Gated DeltaNet; (8) data repetition 1 vs 4 epochs; (9) quality filter. Each arm is a swap against the baseline, so the arms are only comparable if every one trains on the identical token stream.

## 4. Anticipated arguments

**The frontier bettor will say:** the budget is too small for incremental gains; bet on latent-reasoning, looping or memory paradigms (Ouro, Engram, TRM) [B:r1, r4, r3].
*Response:* agreed in spirit, but each bet has to be priced. Ouro used 7.7T tokens, 100x our budget [B:r1 #6]. TRM is 7M on grid tasks [B:r3]. Engram and MoR are author-only [B:r4, r1]. The cheap parts of those bets are tested here as proxy arms (n-gram table, 2-loop). Only what wins gets main-run money. A failed bet costs 3h, not 3 weeks. I will back one large unconventional bet if it passes the proxy: the **datastore plus tool offload** pair, which adds smartness with zero training FLOPs.

**The skeptic will say:** none of this is evidence; the existing model has no dense control, board numbers are mostly author-reported, and a 100M model's knowledge is capacity-bound, so architecture tweaks give single-digit-percent gains.
*Response:* correct, and my plan is built around it: Phase 0 measures speed before anything else, and ablation (2) runs the missing dense control first. I accept that architecture alone will not give a leap. The leaps available at this size are in data (quality filtering, repetition, targeted teacher data) and in external capacity (tools, datastore), which is why those take most of the budget. I will not claim any win without ≥3 seeds and a stated noise floor.

**Both may attack the teacher loop:** 0.2B teacher tokens is small. Yes. That is the honest number given throughput [E]. It is enough for targeted failure repair, not for general distillation, and I would measure the actual rate before promising more.
