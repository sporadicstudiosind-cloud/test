# C2 (evidence skeptic), round 2

Sources: h2-verify.md (H2), h1-broad.md (H1), council-c1-r1.md (C1), council-c3-r1.md (C3), r1-r8.

## 1. Ledger changes

| Item | Was | Now | Why |
|---|---|---|---|
| **Multi-token prediction** | PLAUSIBLE (my own design) | **WEAK / ablation only** | H2 #6: Gloeckle Table S7 shows n=2 and n=4 worse than next-token at 0.3B, and n=4 clearly worse at 0.6B. Code only. Small-model 2025 evidence conflicts (BabyLM-family gain vs KORMo loss, snippets). I wrongly included it in the design. Both C1 and C3 also include it, so I am removing it from the default. |
| MoR / token-level routing | WEAK | **REJECT at 100M** | H2 #1, Table 9: MoR is worse than vanilla at 135M (NLL 2.949 vs 2.843, few-shot 38.1 vs 42.2). It only wins at 1.7B. |
| Block-wise sharing | PLAUSIBLE | **WEAK-PLAUSIBLE** | H2 #2: +0.4 to +0.7 points after 1T tokens, and the paper's own appendix disagrees with its table. This is inside noise at our token budget. |
| Engram n-gram table | PLAUSIBLE | **PLAUSIBLE, downgraded** | H2 #5: MMLU delta is +3.0 (not +3.4). The smallest model tested is 568M active, so nothing exists below that. The Qwen4 teacher itself carries a 20B n-gram embedding (H2 #10), which is circumstantial support for the idea. |
| TinyGSM / tool offload | STRONG | **STRONG, scope narrowed** | H2 #3: 63.1 from 1.8B GPT-3.5 tokens. This is data volume, not architecture. C1's own arithmetic says that is ~70 days of teacher decode, so it cannot be reproduced at that size. |
| Canon layers | UNPROVEN | **PLAUSIBLE** | H1 #1: about 1.3B / 100B tokens, <0.2% params. The abstract is verified. It is cheap and already in the codebase. |
| Gated attention | UNPROVEN | **PLAUSIBLE** | H1 #2: NeurIPS 2025 oral, tested at 1.7B dense on 3.5T tokens. It costs almost no parameters. |
| QK-norm, value residuals, NorMuon, EMA, muP (IMU-1 bundle) | WEAK recipe | **PLAUSIBLE as a bundle** | H1 #3 and #14: ResFormer on 20B tokens claims ~16% fewer params for equal loss. IMU-1's own arithmetic is shaky (r6 #6). They are each near-free. |
| Data source | STRONG (FineWeb-Edu + DCLM) | **STRONG, but swap the ranking** | H1 #18: open-sci-ref at 1.3B/1.7B puts Nemotron-CC-HQ > DCLM > FineWeb-Edu. Use Nemotron-CC-HQ + DCLM. |
| Muon at small scale | PLAUSIBLE | **PLAUSIBLE, magnitude shrinks** | H1 #19: a secondary source puts the gain at 1.1-1.4x for ≤1B, not 2x (UNVERIFIED). |
| Teacher CoT distillation | PLAUSIBLE | **WEAK for reasoning** | H1 #17: students ≤3B do not reliably gain from strong-teacher CoT. The 2604.08880 rebuttal says prior studies lacked baselines. |
| Hyperloop, nGPT, Diff-Transformer | not listed | **WEAK** | Abstract-level only (H1 #5, #6, #13); nGPT's baseline is flagged as weak. |
| Diffusion | REJECT | REJECT | H2 #7: the "100M" is unique tokens, not params; ~29x compute. The conclusion strengthens. |
| Looping | WEAK | **WEAK, single arm** | H2 #12: no 100M looped LM result exists. HRM-Text's 0.6B rows (Table 2, H2 #9) are the only sub-1B recurrent datapoints and should be read before any commitment. |

## 2. Responses to C1 and C3

**C1.** C1's design is the least supported of the three.
- Its three bets are all recurrent core + Engram + teacher PoT. Loop evidence is weak (above), Engram has no data below 568M, and teacher decode is capped at ~200M tokens by C1's own figure.
- Bet 1's own odds are 60% / 25%, and the 25% is the only number that matters. On this board the prior for "beats FLOP-matched dense at 100M" is lower than 25%, because MoR failed at 135M exactly on that comparison.
- C1 also lists an MTP head (now WEAK) and a ~35M table that makes the model "99M total, ~60M non-memory". That is a labeling trick, and the 60M-compute part is the model that must be compared.
- C1 is right on two things: logit KD is no better than plain pretraining at matched FLOPs (r6 #12), and facts are the weakest axis.

**C3.** C3's plan is the closest to what I would build, and I agree with it on method.
- Measure throughput first (Phase 0).
- Run a 25M proxy for 1B tokens, with 3 seeds for noise. This matches H1 #21 (single-seed architecture gaps often fail to replicate).
- Use BPB as the primary metric.
- Expand the eval to ≥200 items per axis. The current set (36 facts, 2 code) cannot resolve differences.
- Run the matched dense control first.
- Cap teacher tokens at 0.15-0.25B.
- Keep the 2-loop core as an ablation, not the default.

I disagree with C3 on three points.
- C3 keeps MTP (now WEAK) and adjacent sharing as the default (+0.4-0.7, within noise).
- 25M proxies may not transfer. H1's overtraining note says Chinchilla-optimal runs failed non-monotonically at 30-75M, so I would run confirmation at the 100M target size for the top two recipes, not only 3B tokens at 25M.
- The "hash table + kNN" pair is promising, but it is still unproven at this size.

## 3. Where I can now agree

- Both C1 and C3 give the right headline: the leaps available at this size are in data and external capacity (tool, datastore, targeted teacher data), not architecture.
- C1: facts are a table problem. I will test it, but as an ablation against a wider-FFN control.
- C3: MoR/MoD routing is irregular on ROCm and, per H2, does not win at 135M. We agree it should be dropped.
- C1 and C3 both drop routed superstacks. So do I (r8 #1-2).

## 4. Final design (about 100M)

| Component | Params |
|---|---|
| Tied embeddings, own 32k BPE | 16.4M |
| 30 layers, d=512, GQA 8/2, SwiGLU 1408, QK-norm | 84.0M |
| Gated attention, Canon (k=4 conv ×4 positions), value residual (all <0.2%) | ~0.3M |
| **Total** | **~101M** |

- **Optional, off the default:** a hashed n-gram table (~20-30M slots, reported separately) and a 1:3 Gated DeltaNet hybrid, each only if its ablation wins.
- **Data:** Nemotron-CC-HQ + DCLM mix, plus a code/math share, ~20-30B unique tokens × up to 4 epochs. Program-of-thought tool data comes from the executor and templates, with teacher text only where the student fails (≤0.2B tokens).
- **Optimizer:** NorMuon + AdamW for embeddings, WSD, EMA, muP.
- **Post-training:** SFT, then rejection sampling on executor-verified tasks, gated on a measured pass rate. No online RL.
- **Inference:** tool offload, and optional kNN datastore / best-of-N with an executor.

## 5. First three experiments (cheapest first)

1. **Phase 0 + measurement (≈4 h).** Measure tok/s at 25M and 100M on the 7800 XT, and Qwen4 single and batched tok/s. Every budget, including the teacher cap, depends on these two numbers. *Kill:* if the 100M run is below 10k tok/s, cut the main run to 20B.
2. **Matched dense control × 3 seeds** (25M, 1B tokens, ~9 h), then the existing 50m-next stack, run against it. The bundle is Canon + gated attention + value residual + QK-norm. *Kill:* if the bundle does not beat the seed-noise floor on BPB (≥2σ), ship plain dense.
3. **Tool offload vs none** on a held-out arithmetic/GSM8K-style set, with fresh unseen problem templates. This needs no pretraining and has the largest expected effect (TinyGSM, GenesisGeo). *Kill:* if the 100M model cannot write correct calls on ≥20% of a held-out set after ~200M tokens of PoT, the tool path is a data problem, not an architecture one. Increase data, don't add architecture.

Ordering after these: Muon vs AdamW, then the Engram table against a param-matched wider FFN, then GDN hybrid, then a single sharing arm. MTP last, as an ablation only.
