# C2 (evidence skeptic), round 1: Iridium-2 (~100M)

h1-broad.md and h2-verify.md were not present when I wrote this. I read r1-r8 in full and fetched two abstracts myself.

- MobileLLM (https://arxiv.org/abs/2402.14905): the abstract confirms +2.7% / +4.3% at 125M / 350M over prior SOTA. Block-wise sharing (LS) adds only +0.7% / +0.8% on top.
- Saunshi et al. (https://arxiv.org/abs/2502.17416): the abstract says a looped model "nearly matches" a kL-layer model on synthetic tasks, and is "competitive with, or sometimes better than" it on reasoning downstream. It says nothing about perplexity. R2's "worse perplexity than iso-FLOP" claim (r2 item 4) is not in the abstract, so it stays UNVERIFIED until someone reads the body.

## Skeptic's ground rules
1. Nothing counts that was shown only on puzzles (HRM/TRM, Coconut ProsQA, CLRS).
2. Nothing counts that was shown only at 1B+ (Ouro, Huginn, Engram-27B, Memory Layers, HRM-Text).
3. Nothing counts that is author-reported without a compute- and token-matched baseline.
4. The Iridium-1 evidence is one 60M, 5B-token run with no matched dense control (task brief). Every Iridium-1 feature is therefore UNPROVEN, including the ones we built.

## 1. Evidence ledger

| Idea | Verdict | Reason (source) |
|---|---|---|
| Deep-thin dense AR transformer, GQA, SwiGLU, tied embeddings (MobileLLM) | STRONG | ICML paper; the only 125M-scale architecture evidence that is a controlled comparison, +2.7% over prior SOTA (r1 item 11; arXiv 2402.14905, verified by me) |
| Block-wise weight sharing (MobileLLM-LS) | PLAUSIBLE | +0.7% at 125M, a small gain, but it costs no unique parameters (same sources). The gain is within seed noise unless replicated. |
| Full looping, 5+ loops (Huginn / Ouro / LOTUS) | WEAK at 100M | Evidence is at 1.4B-3.5B and 3B (r1 items 5-6; r2 item 3). LOTUS needs ≥5 loops, which multiplies compute 5x. Saunshi's own finding is mixed (above). |
| MoR token-level recursion routing | WEAK | Authors-only; no replication; irregular gathers on ROCm may erase the FLOP savings (r1 item 4, open question 4) |
| PonderNet halting | REJECT | No LM-scale result; ACT collapses to fixed depth (r1 items 1-2). Iridium-1 already carries this and it is untested. |
| Mixture-of-Depths | WEAK | Isoflop gain ≤1.5%, unverified number (r1 item 3) |
| HRM / TRM / hierarchy | REJECT for LM | Puzzle-only. ARC Prize found hierarchy irrelevant and outer-loop refinement and augmentation did the work (r3 item 1; https://arcprize.org/blog/hrm-analysis). |
| HRM-Text (1B) | WEAK | The matched-FLOP baseline is weaker than typical, token budgets are unequal, and there is no hierarchy ablation (r3 item 4) |
| Deep supervision with detached carry | PLAUSIBLE | TRM ablation: 1-step gradient 56.5% vs 87.4% on Sudoku. This is a puzzle result and the "doubling" claim is UNVERIFIED (r3 items 2-3). It costs nothing to ablate. |
| Latent CoT (Coconut, pause, Quiet-STaR) | REJECT | Coconut is below CoT on GSM8K; pause 16.4 vs 16.5 no-CoT (r2 items 1, 7, 8) |
| CODI-style compressed CoT | WEAK | GPT-2 only, 36 h on an A100, one task family (r2 item 2) |
| Program-of-thought data + executor (TinyGSM) | STRONG | A 125M model reaches 63% on GSM8K (r2 item 6; arXiv 2312.09241). The caveat is that the data came from GPT-3.5, so it is a data win and not an architecture win. |
| Neuro-symbolic offload (calculator / Python) | STRONG | GenesisGeo 0.6B + symbolic engine (r8 item 4); TinyGSM corroborates. Domain is narrow. |
| Muon / NorMuon | PLAUSIBLE | Muon vs AdamW is replicated across labs (r6 item 4); NorMuon's +11% over Muon is single-lab (r6 item 5). Iridium-1 already uses NorMuon. |
| Multi-token prediction | PLAUSIBLE | 13B-only, and the authors say gains grow with size (r5 item 11). Cheap to ablate. |
| Repeated data ≤4 epochs | STRONG | 400+ models, 10M-9B, JMLR (r6 item 11; arXiv 2305.16264) |
| Quality filtering (FineWeb-Edu / DCLM mix) | STRONG | Replicated by SmolLM2 (r6 item 8) |
| Curriculum | WEAK | Gains shrink with scale (arXiv 2601.21698, r6 item 9) |
| Logit KD at matched FLOPs | WEAK | MiniPLM v1 reports KD ≈ or < plain pretraining at controlled FLOPs (r6 item 12) |
| MiniPLM offline reweighting | PLAUSIBLE | 200M students, ~2.4x data reduction, whose own v1 text needs checking; the offline teacher cost is amortized (r6 item 12) |
| Teacher synthetic data (phi-style) | PLAUSIBLE | Self-reported, contamination risk. Throughput is the hard cap: ~1-10B tokens is not feasible at 50 tok/s, and the 500 tok/s figure is unmeasured (r7 throughput estimate). |
| LLM2LLM student-error loop | PLAUSIBLE | 7B, +24% on GSM8K at low data (r7); smaller teacher budget fits |
| Online RL / GRPO at 100M | REJECT | No positive sub-1B result; all-fail groups give zero advantage (r7 item 4) |
| Rejection-sampled self-training (STaR/ReST) | PLAUSIBLE, gated | Needs above-chance pass rate; GPT-2 could not bootstrap (r7 item 7, UNVERIFIED). Only on verifiable tasks. |
| AZR self-play | WEAK | Smallest model is 3B (r7 item 5) |
| Masked diffusion | REJECT at this budget | 100M, 33B tokens: AR 22.32 vs MDLM 27.04 PPL (r5 item 1). Wins only on repeated 100M-token corpora at ~29-100x compute (r5 items 2-3). |
| Byte / BLT / H-Net / LCM | REJECT | Byte-AR needs ~8-10x FLOPs (r5 items 8, 13); BLT's entropy model is ~100M by itself; H-Net evidence is 0.7B-1.6B only |
| Energy-based transformers | WEAK | Abstract only, author-reported, higher inference cost (r5 item 7) |
| Hash n-gram memory (Engram) | PLAUSIBLE | 27B only, author-reported; the table costs ~0 FLOPs and no independent replication exists (r4 item 11). Closest to the owner's "unconventional but cheap" ask. |
| PKM / Memory Layers | WEAK | Gains need 1T tokens (r4 item 2) |
| kNN-LM / RETRO datastore | PLAUSIBLE | kNN-LM's 15.79 WikiText-103 is a real, replicated-in-spirit result; datastore costs disk and latency, and the claim is on WikiText only (r4 item 3) |
| TTT / Gated DeltaNet backbone | PLAUSIBLE | GDN 1.3B/100B: avg 55.32 vs 52.25 (Transformer++) (r4 item 9). TTT at 125M is "matches or exceeds" with no numbers (r4 item 7). Hybrid is the reasonable form. |
| Titans / ATLAS | WEAK | Long-context claims, not short-context smartness (r4 items 5-6) |
| PLE | WEAK | No ablation, accounting only (r4 item 10) |
| MoE at 100M | WEAK | No sub-500M study; the "illusion of specialization" papers hit exactly Iridium-1's 4-superstack premise (r8 items 1-2) |
| Model merging | WEAK | Only plain task arithmetic reliably works (r8 item 3) |
| Hyper-connections, MLA, gated attention, canon layers, context memory, loop lens, image/audio encoders | UNPROVEN | No board evidence at 100M; MLA and the encoders cost params. Drop until a matched ablation exists. |
| JEPA aux loss | WEAK | Vision-only evidence (r8 item 7) |
| IMU-1 recipe | WEAK | Its own numbers are internally inconsistent (r6 item 6); use it as a checklist only |

## 2. Proposed design (STRONG + PLAUSIBLE only)

**Core: deep-thin dense AR transformer with an Iridium-1-style cheap add-on set.**

| Component | Params |
|---|---|
| Tied embeddings, own 32k BPE vocab (a 150k teacher vocab would cost ~77M at d=512, so not shared) | 16.4M |
| 30 layers, d=512, 8 heads / 2 KV (GQA), SwiGLU hidden 1408, QK-norm | 84.0M |
| 3 extra MTP heads (shared embedding, one small projection) | ~0.8M |
| Gated DeltaNet in ~3 of every 4 layers if the hybrid ablation wins (parameter-neutral swap) | 0 net |
| **Total unique, active** | **~101M** |
| Off-accelerator Engram n-gram table (reported separately, not counted), if the ablation wins | up to ~100M slots in host RAM |

I would not ship block-wise sharing in the first build, because +0.7% does not justify 2x compute. If it wins, spend the freed unique parameters on width.

**Training system**
- 40B unique-quality tokens (FineWeb-Edu + DCLM 60/40 mix) × up to 2-4 epochs gives 80-100B effective tokens. Repeats are free to ~4 epochs.
- Data mix includes TinyGSM-style program-of-thought data and a calculator/Python tool, so arithmetic and math go through the executor.
- NorMuon and WSD, as already in Iridium-1.
- MTP auxiliary heads, dropped at inference or used for self-speculation.
- Teacher budget: cap at ~100-300M teacher tokens (feasible by r7's own arithmetic), spent on LLM2LLM-style targeted data for facts and code only. No teacher logit KD.
- Post-training: SFT, then rejection-sampled self-training on executor-verifiable tasks, but only if pass@8 on the target tasks is above a threshold. No online RL.

## 3. Experiments to promote PLAUSIBLE to STRONG (cheapest first)

All runs are 100M-class, ~2B tokens, 3 seeds, matched tokens. Report validation loss, HellaSwag/ARC-E/SciQ, and a held-out arithmetic set. A seed spread of ±0.02 loss means anything smaller is noise.

1. **Matched dense control.** Iridium-1 stripped to dense vs the full stack, at 60M (we already have the baseline run). *Kill:* if the full stack is not ≥0.03 val loss better than dense, drop every unproven Iridium-1 feature wholesale.
2. **MTP, n=1 vs 2 vs 4.** ~1 day per arm. *Kill:* downstream avg gain <0.5pt, or val loss worse.
3. **Optimizer: AdamW vs Muon vs NorMuon.** *Kill:* <5% token efficiency to reach the same loss.
4. **Engram-style hashed n-gram table on top of dense.** Must be compared at iso-active-FLOPs and also against the same extra parameters spent on a wider FFN. *Kill:* does not beat the wider-FFN control on facts (HellaSwag, SciQ, LAMBADA).
5. **Gated DeltaNet hybrid (1:3) vs pure attention.** *Kill:* val loss worse, or ROCm throughput below 70% of the baseline.
6. **Block-wise sharing (2x) vs width-matched dense at iso-FLOPs.** *Kill:* <0.5pt downstream. Run a looped-at-5x arm only if this one wins.
7. **Tool offload vs none on held-out arithmetic/GSM8K-style items.** Cheapest of all and probably the largest single win. *Kill:* none expected; this one is a measurement.
8. **LLM2LLM loop, 1 round, ~50M teacher tokens, vs 50M tokens of extra filtered web.** *Kill:* <1pt on target tasks.

## 4. What the others will argue, and my rebuttal

**The frontier bettor ("you picked the age-old recipe; the owner rejected that").** They will push full recurrent depth (Ouro/Huginn/LOTUS), HRM-Text, and Engram or Memory Layers.
- Rebuttal: every headline number they will cite is at 1B or above, author-only, and without a matched baseline (r1 items 5-6, r3 item 4, r4 item 2). The one iteration-heavy result at our size is TRM, and it is a puzzle result (r3).
- My design is not the "age-old" recipe: MTP, Engram, Gated DeltaNet, tool offload and executor-verified self-training are all non-default. The difference is that each carries a kill criterion.
- If they want one frontier bet, I would back Engram. It has near-zero FLOP cost and it fits the "memory without compute" principle. I would not back full looping.

**The compute engineer ("you can't afford 8 ablations on one 7800 XT and 30 T4-hours a week").**
- Rebuttal: concede part. Ablations 2-5 at 100M and 2B tokens are each ~12-24 GPU-hours on the 7800 XT. The run order is: tool offload (needs no pretraining), the dense control, then MTP and optimizer in parallel on Kaggle.
- I accept their point that irregular routing (MoR, MoD, ponder halting) is a throughput risk on ROCm (r1 open question 4). I would add that this is another reason to drop them.
- I disagree if they argue the teacher can supply billions of tokens: r7's own estimate is 100M tokens in 2.3 days only at an unmeasured 500 tok/s. The first action is the `llama-bench` measurement.
- If a teacher is unavailable, the design still stands: Engram, MTP and executor data do not need it.

## Blunt bottom line
The only items I would bet money on today are deep-thin dense AR, filtered and repeated data, a tool/executor path, and Muon-family optimizers. Everything else, including most of Iridium-1, is a hypothesis until run 1 reports.
