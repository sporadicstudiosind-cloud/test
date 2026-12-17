# C3 round 2: compute-feasibility engineer

[E] = my estimate. [H2#n] = H2 verification row n. [B:rN] = board file.

## 1. Cost-table changes after H2

| Item | R1 status | R2 status | Reason |
|---|---|---|---|
| MTP aux heads | "include" | **drop from default; ablate only on code data** | Worse than NTP at 0.3B, tied at 0.6B [H2#6]. KORMo also found it lower at small scale. |
| Token-level routed recursion (MoR) | ablation arm | **cut** | Loses to vanilla at 135M and 360M on NLL [H2#1]. The ROCm gather risk adds to the case. |
| Block-wise sharing | free default | **ablation arm only** | Gain is +0.4 to +0.7 points after 1T tokens [H2#2]. This is noise-level at a 1B-token proxy, so I cannot resolve it there, and it is not worth a default. |
| Fixed-k looping | ablation arm | **keep as the one real architecture bet** | The only idea whose cost I can price: k=2 is ~2x FLOPs for the looped part. Evidence at 100M is nil, so it carries a kill rule. |
| N-gram/Engram table | arm | **keep, but resize** | Engram's gain is +3.0 MMLU at ≥568M active [H2#5], and nothing exists below that. Our codebase already has `ngram_table_size`. It adds ~0 FLOPs. Test cost is 3h. |
| Qwen4 teacher | text data only | **same, plus its tokenizer fact** | Ships its own 20B n-gram embedding and MTP, 256 experts, 3B active. Offload is dominated by expert transfer, so it is slow on 16 GB [E]. |
| Cross-tokenizer logit KD (ALM, X-Token) | out | **out for phase 1** | Needs teacher forward passes over the corpus: a 3B-active forward is ~6e9 FLOPs/token, so 1B tokens ≈ 6e18 FLOPs ≈ 4-5 days of pure 7800 XT time if it fits in memory, which it does not without offload [E]. Text-level data first. |
| TinyGSM-style PoT set | planned | **keep, scale it down** | 125M gets 63.1 from **1.8B teacher tokens** [H2#3]. We cannot generate that: at 200-300 tok/s it is ~70-100 days of teacher time [E]. Use a 100-200M-token seed set, then self-expand with the student (rejection sampled and executor-checked). |
| Data source | FineWeb-Edu | **Nemotron-CC-HQ or DCLM first** | H1 ranks Nemotron-CC-HQ > DCLM > FineWeb-Edu (open-sci-ref). Download and tokenization are CPU-only and free. |

Net effect: the default model is simpler than R1 and cheaper. All the architecture risk concentrates in one dial, loop count k.

## 2. Responses

**To C1 (frontier bettor).** C1's design stacks a looped core, a 35M n-gram table and MTP heads. Two of those three have just been weakened: MTP [H2#6] and routed recursion [H2#1]. C1's "bounded 3-week downside" holds only if the bets are tested one at a time, so I accept C1's staged kill-tests. I disagree on two points. (a) C1's 32k new tokenizer is right and I adopt it. A 150k vocab at 100M wastes ~30-60M params on embeddings. (b) C1 says teacher use is mostly scoring. Prefill scoring is ~10x cheaper than decoding per token [E], so I agree, and I would use it to select data (MiniPLM-style [B:r6]) rather than generate it.

**To C2 (skeptic).** C2's ground rules, which reject anything shown only above 1B or only on puzzles, are now corroborated by H2 in three places. I accept dropping sharing and MTP from the first build. I disagree with one thing: C2 says "do not ship sharing because it doubles compute". That is wrong for pure sharing. Adjacent-block tying costs 0 extra FLOPs. Only *looping* (re-running) costs FLOPs. The reason to skip it is that the gain is too small, not the cost. C2 also asks for noise floors first. I fully agree, and that is experiment 1.

## 3. Merged plan (proposal all three could sign)

**Default model (the "floor"):** dense deep-thin decoder, ~100M total (about 70M non-embedding, 32k vocab), GQA, SwiGLU, QK-norm, Canon, gated attention, NorMuon, WSD, EMA. All exist in this codebase [C]. Trained on Nemotron-CC-HQ/DCLM mix, ≤4 epochs, 30-40B tokens. Routed superstacks off by default (no matched control exists).

**Three bets, each with a kill rule, tested at proxy scale, each independent:**
1. **Loop k=2** over the middle layers. Keep only if it beats dense at equal wall-clock on bits/byte and reasoning evals.
2. **N-gram table** (~20-35M, CPU-movable). Keep if ≥ +1 sigma on knowledge evals at equal FLOPs.
3. **Executor + data:** PoT/tool data (100-200M teacher tokens, plus student self-expansion) and the executor at inference. This is the bet I am most confident in, because 63.1 GSM8K at 125M is a verified table value [H2#3].

**Teacher budget:** ≤0.3B decode tokens in total, plus prefill scoring over the corpus. Measure real tok/s before committing.

**Timeline (~12 weeks, matching R1):** week 0 measure; weeks 1-4 proxy ablations; weeks 2-5 data + teacher generation in idle slots; weeks 5-9 main run; weeks 9-11 teacher failure-repair + rejection-sampling SFT; week 12 eval. The main run proceeds at 20k tok/s ≈ 20-25 days for 30-40B tokens [E]. If measured throughput is <10k tok/s, cut tokens to 20B.

## 4. First three experiments

| # | Experiment | Compute | Wall-clock | Decision it makes |
|---|---|---|---|---|
| 1 | **Measure + noise floor.** tok/s of the 25M and 100M dense model under ROCm (bf16 vs fp16, torch.compile on/off, flash-attn availability); `llama-bench` for Qwen4-35B-A3B, single and batched, for several offload splits. Then 3 seeds of the 25M dense baseline, 1B tokens, on the chosen data. | 3 × 3h + ~4h benches | **~1.5 days** | Sets every later estimate and the minimum detectable effect. If seed spread is above ~1% bits/byte, 1B-token ablations cannot resolve +0.7 effects, and the plan has to switch to 3B-token runs, which cuts ablations to ~12/month. |
| 2 | **Matched controls for the existing preset.** `iridium-50m-next` shape scaled to 25M, versus the codebase's `-control-random` and `-control-dense` presets, same data stream, 1B tokens, 1 seed each (+2 for the winner). | ~4 runs × 3-4h | **~1 day**, parallel on Kaggle | Closes the "no dense control" gap [task brief]. Decides whether the routed superstacks stay. If they lose to dense at equal compute, they are removed and the XLA problem goes with them. |
| 3 | **Loop k=2 vs dense at equal wall-clock** (not equal tokens), plus n-gram table on/off, in one 2×2. 25M, 1B-token budget for dense and ~0.55B tokens for looped-equivalent time. | 4 runs × ~3h | **~1 day** | Decides bets 1 and 2 independently. A single-seed screen; any win is replicated with 2 more seeds before it reaches the main run. |

Experiments 1-3 take about 3.5 days, so before week 1 ends the plan will either be confirmed or rescaled with measured numbers rather than assumptions.
