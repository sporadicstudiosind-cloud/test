# R4: memory and test-time learning

Scope: capability added by memory or test-time state without many dense trainable params, judged for a ~100M-param budget (Iridium-2). Verification: abstracts and snippets read via WebSearch/WebFetch; anything not seen in a primary source is marked UNVERIFIED.

## 1. Product-key memory (PKM), Lample et al. 2019 (old)
- **Idea:** Replace an FFN with a large key-value table (up to millions of slots). Keys are factored into two sub-key sets (product quantization), so top-k lookup is cheap.
- **Key result:** NeurIPS slides report a 12-layer model with PKM matching or beating 24-layer baselines at about half the runtime. Exact benchmark tables not retrieved.
- **Source:** https://arxiv.org/abs/1907.05242 ; https://proceedings.neurips.cc/paper/2019/hash/9d8df73a3cfbf3c5b47bc9b50f214aff-Abstract.html
- **Confidence:** medium (primary paper exists; numbers from slides).
- **Relevance to 100M:** Directly usable: a memory of several million slots adds parameters but little FLOPs. Counts against the total-param budget. Few small-scale replications found.

## 2. Memory Layers at Scale, Meta FAIR 2024 (arXiv 2412.09764; ICML 2025)
- **Idea:** Trainable key-value memory replaces the FFN in one or more layers; parallelized sparse lookup with a shared-key design and custom kernels.
- **Key result (abstract):** Scaling laws up to 128B memory params; base models up to 8B trained on 1T tokens. Memory models beat dense models with more than 2x the compute, and beat matched MoE. Gains largest on factual tasks. The arXiv abstract gives no numeric factual-QA values; a third-party summary claims >100% factual-accuracy gain on factual QA (UNVERIFIED, check the paper body).
- **Source:** https://arxiv.org/abs/2412.09764 ; code https://github.com/facebookresearch/memory
- **Confidence:** high that it exists and the authors' claims are as stated; medium on magnitudes (author-reported, no independent replication found).
- **Relevance to 100M:** The most mature version of PKM. Memory params count toward total size, but compute stays near dense. Whether it helps at 100M with 30-100B tokens is untested in what I found. Key open question: with 1T-token training, the gains may need far more data than our budget.

## 3. kNN-LM, Khandelwal et al. 2019/ICLR 2020 (old)
- **Idea:** Interpolate the LM with a nearest-neighbor lookup over a datastore of (context embedding, next token) pairs from training data. No extra training.
- **Key result:** WikiText-103 perplexity 15.79 (new SOTA at publication). Paper reports that a 100M-token model plus kNN over a 3B-token datastore can beat training on the 3B tokens. Baseline ~18.7 (implied by the 2.9-point gain; my recollection of the paper says 18.65, UNVERIFIED).
- **Source:** https://arxiv.org/abs/1911.00172 ; https://iclr.cc/virtual/2020/poster/1815
- **Confidence:** high for the headline number.
- **Relevance to 100M:** Very strong fit. Datastore is non-parametric, so it does not count as model params (only as disk/RAM). This is the clearest "smartness without parameters" result. Cost is inference latency and datastore build. The data-efficiency claim is the one most relevant to a 30-100B-token budget.

## 4. RETRO, DeepMind 2021/ICML 2022 (old)
- **Idea:** Chunked cross-attention to a frozen BERT-retrieved database of up to 2T tokens.
- **Key result:** Paper claims comparable performance to GPT-3 and Jurassic-1 on the Pile with 25x fewer parameters; gains continue up to at least 7B. Reported as bits-per-byte, not perplexity. The 7.5B perplexity figure was not retrieved.
- **Source:** https://arxiv.org/abs/2112.04426 ; https://proceedings.mlr.press/v162/borgeaud22a.html
- **Confidence:** high that the paper exists; medium on the 25x claim (author-reported comparison, not a like-for-like compute match).
- **Relevance to 100M:** The retrieval database is free in parameter terms, but the retriever and chunked cross-attention add trainable params and compute. The database size needed to matter is large (billions of tokens), which is a data-storage cost, not a param cost.

## 5. Titans, Google 2024/NeurIPS 2025 (arXiv 2501.00663)
- **Idea:** Neural long-term memory (a small MLP) updated at test time by gradient steps; "surprise" (input gradient) decides what is written; decay manages capacity. Three integration variants: memory as context, as layer, or gated branch.
- **Key result:** Claims beat Transformers at the same context window and stay competitive with full-context Transformers; scales past 2M tokens. Numbers were not retrieved from the snippets (UNVERIFIED).
- **Source:** https://arxiv.org/abs/2501.00663 ; https://research.google/pubs/titans-learning-to-memorize-at-test-time/
- **Confidence:** medium (primary paper; no numbers verified).
- **Relevance to 100M:** The memory MLP is a small trainable block (adds params but not much). Test-time updates cost compute per token. Most value is for long context, which is not the stated goal.

## 6. ATLAS, Google 2025 (arXiv 2505.23735; ICML 2026)
- **Idea:** Extends Titans-style memory by optimizing the memory over a window of current and past tokens rather than purely online updates ("omega rule").
- **Key result (author claims):** Beats Transformers and recent linear recurrent models on language modeling, common-sense, recall and long-context tasks; reported +80% accuracy over Titans at 10M context on BABILong.
- **Source:** https://arxiv.org/abs/2505.23735 ; https://proceedings.mlr.press/v306/behrouz26b.html
- **Confidence:** medium. Accepted at ICML 2026 (peer-reviewed), but the headline is a long-context result.
- **Relevance to 100M:** Long-context focused. Weak evidence that it improves short-context "smartness" at 100M.

## 7. Test-time training layers (TTT), Sun et al. 2024 (arXiv 2407.04620)
- **Idea:** Hidden state is a small model (TTT-Linear, TTT-MLP) updated by a self-supervised gradient step per token.
- **Key result:** v1 tested 125M to 1.3B against Transformer and Mamba; TTT-Linear and TTT-MLP match or exceed baselines. TTT-Linear faster than Transformer at 8k context with preliminary systems work. Exact per-scale numbers not retrieved (UNVERIFIED).
- **Source:** https://arxiv.org/abs/2407.04620 ; https://arxiv.org/html/2407.04620v4
- **Confidence:** medium-high (peer-reviewed lineage; 125M scale is in range).
- **Relevance to 100M:** Strongest direct match to our size range in this list. Recurrent state adds no params; cost is per-token inner loop. Worth testing as a drop-in layer at 125M.

## 8. Fast weights (Schmidhuber 1991-93; Schlag, Irie, Schmidhuber 2021)
- **Idea:** A slow net writes into a fast-weight matrix that acts as a memory. Schlag et al. show linear attention is equivalent to fast-weight programmers, expose the capacity limit of purely additive writes, and propose a delta-rule update plus a learned per-token learning rate.
- **Key result:** Conceptual equivalence and capacity argument (ICML 2021, PMLR 139:9355-9366). Specific 1992 paper details not verified.
- **Source:** https://arxiv.org/abs/2102.11174 ; https://proceedings.mlr.press/v139/schlag21a.html
- **Confidence:** high (peer-reviewed).
- **Relevance to 100M:** This is the theory behind the delta-rule family below. Useful for understanding, not a standalone method.

## 9. Gated DeltaNet (Yang, Kautz, Hatamizadeh; arXiv 2412.06464; ICLR 2025)
- **Idea:** Linear-attention state updated with a gated delta rule (erase plus write), i.e. an associative memory with a forget gate.
- **Key result (1.3B, 100B FineWeb-Edu tokens, from paper Table 3 as read in a search snippet):** average zero-shot 55.32 vs 52.14 (DeltaNet) and 52.25 (Transformer++); Wikitext ppl 16.42 vs 17.71; LAMBADA ppl 12.17 vs 16.88. Hybrid H1 reaches 56.40. Sourced from snippet, treat as near-verified.
- **Follow-up:** Gated DeltaNet-2 (arXiv 2605.22791) decouples erase and write; reports best overall at 1.3B/100B tokens. Numbers UNVERIFIED.
- **Source:** https://arxiv.org/abs/2412.06464 ; https://arxiv.org/html/2605.22791
- **Confidence:** medium-high for GDN numbers; low-medium for GDN-2.
- **Relevance to 100M:** Strong 1.3B/100B-token baseline that is trainable on our budget. Adds no memory params beyond the layer itself. Probably the best recurrent-memory candidate to compare against a Transformer at 100M.

## 10. Gemma 3n per-layer embeddings (PLE), Google 2025
- **Idea:** Each layer gets its own token-indexed embedding vector, computed from a per-layer lookup table kept off the accelerator (CPU or fast storage) and added as a residual.
- **Key result (Google docs):** E2B has ~5B raw params but ~1.91B effective memory load. No ablation found in the docs.
- **Source:** https://ai.google.dev/gemma/docs/3n ; https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings.md
- **Confidence:** high for the parameter accounting; low for quality benefit (no ablation seen).
- **Relevance to 100M:** The "E" in the name hides the lookup tables. For Iridium-2 this is a way to hold a big vocabulary/per-layer table off-accelerator. Counts toward total params if we report size honestly.

## 11. Engram, DeepSeek 2026 (arXiv 2601.07372)
- **Idea:** Modernized N-gram embedding memory: hashed multi-head n-gram lookup, context-gated fusion, O(1) deterministic addressing that can be prefetched from host RAM. Adds a "conditional memory" sparsity axis next to MoE.
- **Key result (abstract, author-reported):** Engram-27B beats a strictly iso-parameter, iso-FLOPs MoE-27B. Deltas: MMLU +3.4, CMMLU +4.0, BBH +5.0, ARC-C +3.7, HumanEval +3.0, MATH +2.4, Multi-Query NIAH 84.2 to 97.0. Reports a U-shaped scaling law for MoE vs memory allocation. Offloading a 100B table costs <3% overhead. Training tokens for these runs: UNVERIFIED (one secondary source says 262B).
- **Source:** https://arxiv.org/abs/2601.07372 ; https://github.com/deepseek-ai/Engram
- **Confidence:** medium. Primary source, large lab, but the table was not read and there is no independent replication. The per-benchmark baseline for the MMLU delta was not confirmed.
- **Relevance to 100M:** The most directly relevant 2026 idea. It is an explicit "more memory, same compute" axis, which matches our rules. Unknown whether the U-curve holds below 1B params. Likely the best candidate to test at 100M: an n-gram table costs no FLOPs.

## 12. Other 2026 work seen (low-confidence; not read in detail)
- AllMem (arXiv 2602.13680): sliding-window attention plus non-linear TTT memory on Qwen3 0.6B/1.7B. Not 100M.
- Locas (arXiv 2602.05085): FFN-shaped parametric memory, +0.02% params, evaluated on PG-19 and LoCoMo. Interesting for budget, numbers UNVERIFIED.
- In-Place TTT (arXiv 2604.06169, ByteDance Seed): adds TTT to existing MLP blocks without new modules. Claimed for existing LLMs; numbers UNVERIFIED.
- No 2026 result found for a 100M model with a memory or TTT layer.

## Most promising for 100M
1. **kNN-LM-style datastore (plus Engram-style n-gram tables):** zero trainable FLOPs, data-efficiency claim directly on our budget, no reported failure at small scale. Cost is latency and storage. Fits the "smartness per param" question best because datastore params do not count toward the model.
2. **Engram (2026):** the only recent result that explicitly treats static memory as a sparsity axis with iso-FLOP comparison. Testable at 100M cheaply because lookups are deterministic.
3. **Gated DeltaNet / TTT-layer backbone:** strong, reproducible baseline at 1.3B/100B tokens; TTT was tested at 125M. Use as the recurrent-memory arm of a comparison.
4. **PKM / Memory Layers:** strong author claims but tested at 1T tokens and 8B base. At our budget the memory is likely under-trained. Test at small scale with a few million slots.
5. **Gemma 3n PLE:** useful for accounting and offload, weak evidence for quality gains.

Ranking rule: evidence at small scale and fit to a no-FLOPs-added budget.

## Overhyped or weak evidence
- RETRO "25x fewer parameters": a self-selected comparison, not compute-matched; the retrieval database is billions of tokens, which is hidden cost.
- Titans and ATLAS headline claims are mostly long-context (BABILong 10M); little evidence for short-context smartness at 100M.
- Memory Layers "+100% factual accuracy" is a third-party-sourced figure, UNVERIFIED.
- Gemma 3n PLE "2B" is an accounting convention; it says nothing about quality.
- Engram 2026 numbers are author-reported with no independent replication; the MMLU baseline is unclear.
- Fast weights (1990s) and PKM (2019) are old ideas with few modern small-scale replications; treat as design inspiration.

## Open questions
- Does the kNN-LM data-efficiency result (100M model + 3B datastore beats 3B-token training) hold for a model trained on only 30-100B tokens with a modern tokenizer?
- Does Engram's U-shaped allocation curve hold below 1B params? The paper's smallest model is far above our size.
- Should memory parameters (PKM, Engram tables, PLE) count against the 100M budget? Proposal: report active params and total params separately, and fix the active budget at 100M.
- Does a Gated DeltaNet or TTT backbone at 100M beat a Transformer at matched tokens? Needs our own run.
- Training tokens and exact tables for Engram and Memory Layers are still to be read in full paper HTML.
