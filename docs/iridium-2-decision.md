# Iridium-2 (~100M): design decision

Date: 2026-12-17. Inputs: eight researchers (r1-r8), a broad sweep (h1), a fact-check
of every decision-critical claim (h2) and two rounds of a three-member council
(c1 frontier bettor, c2 evidence skeptic, c3 compute engineer). All files are in
`docs/research/2026-12-council/`. Numbers below are from h2-verify.md unless marked.

## Thesis

At 100M parameters the evidence does not support a new core architecture that
beats a well-trained dense transformer. It does support moving capability *out of
the dense weights*: cheap lookup memory for facts, an executor for reasoning, a
verifier at test time, and a teacher spent only on the student's failures.
Iridium-2 is a **small compute core inside a memory-and-tools system**, the same
direction the large labs took (Qwen4-35B-A3B ships a 20B n-gram embedding next to
a 3B-active core).

## What the fact-check killed

| Claim | Verified reality |
|---|---|
| Mixture-of-Recursions wins at small scale | Loses to vanilla at 135M (NLL 2.949 vs 2.843; few-shot 38.1 vs 42.2) and 360M; wins only at 1.7B |
| Multi-token prediction helps | Worse than next-token at 0.3B and 0.6B (Gloeckle Table S7, code) |
| Layer sharing is a big win | +0.4 to +0.7 at 125M, after 1T tokens |
| Diffusion beats AR at "100M" | 100M *unique tokens*, ~29x the FLOPs; AR wins compute-matched |
| HRM/TRM transfer to language | TRM: puzzles only; HRM's ARC gain came mostly from outer refinement and augmentation |
| RL works on tiny models | No positive result below ~500M found |
| Teacher CoT makes small students reason | Students <=3B do not reliably gain (h1) |

## Decision

**Default model (the floor), ~100M:** own 32k BPE with tied embeddings; ~30 layers at
d=512, GQA, SwiGLU, QK-norm; Canon layers and gated attention (both already in the
codebase); NorMuon + WSD + EMA. Routed superstacks, PonderNet, MoR, MTP, diffusion,
byte models and online RL are out of the default.

**Three bets, each tested against a matched control with a kill rule:**
1. **N-gram memory table** (20-35M hashed slots, ~0 FLOPs, `ngram_table_size` exists).
   Keep only if it beats the same parameters spent on dense FFN on knowledge evals,
   confirmed at 100M/2B tokens. Unverified below 568M active.
2. **Loop k=2 over the middle layers**, at equal wall-clock (not equal tokens). If it
   wins, Iridium's halting and loop lens carry over. Prior: ~10% (c1, after h2).
3. **Executor-first reasoning:** program-of-thought data (TinyGSM: 125M -> 63.1%
   GSM8K, but from 1.8B teacher tokens), a Python/calculator tool, best-of-N with
   executor verification. Strongest evidence of the three.

**Data:** Nemotron-CC-HQ + DCLM ranked above FineWeb-Edu (open-sci-ref, h1), filtered,
up to 4 epochs (Muennighoff 2023), plus math/code share. Check each dataset's licence
before use.

**Teacher (Qwen4-35B-A3B, Apache 2.0, 3B active):** prefill scoring to select data
(~10x cheaper than generating, c3 estimate); at most ~0.3B generated tokens, aimed at
the student's failures (LLM2LLM-style); a student-only baseline first. No logit
distillation in phase 1 (vocab mismatch, offload cost).

**Post-training:** SFT, then rejection sampling on executor-verified tasks. Online RL
only if a later model shows non-trivial pass rates.

## First experiments (about 4 days)

1. **Measure** (~1.5 days): tok/s for 25M and 100M dense on the 7800 XT under ROCm;
   `llama-bench` for Qwen4 single and batched; 3 seeds of a 25M dense baseline on 1B
   tokens for the noise floor. If 100M runs below 10k tok/s, cut the main run to 20B
   tokens; if seed spread exceeds ~1% bits/byte, switch ablations to 3B tokens.
2. **Controls** (~1 day): 50m-next shape at 25M vs `-control-dense` vs
   `-control-random`, same data. Decides whether routed superstacks survive at all.
3. **2x2 screen** (~1 day): loop k=2 vs dense (equal wall-clock) x n-gram table on/off;
   winners replicated with 2 more seeds and confirmed at 100M before the main run.
4. **Tool pilot:** tool offload vs none on held-out arithmetic/GSM8K-style problems
   with unseen templates.

Main run: 30-40B tokens, ~3-4 weeks on the 7800 XT (estimate until measured).
Evaluation needs >=200 items per axis; the current battery (36 facts, 2 code) cannot
resolve differences.

## Dissent kept on record

- c1: do not drop Iridium-1's near-free features wholesale after one miss; test
  Canon, gated attention and value residuals singly.
- c2: 25M proxies may not transfer; confirm the top two recipes at 100M.
- c3: 1B-token proxies cannot resolve +0.7-point effects; widen budgets if the noise
  floor demands it.
