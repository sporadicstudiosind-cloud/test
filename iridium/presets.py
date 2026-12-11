"""Named, ready-to-train configurations, ordered by what Iridium 1.0 is for.

The priority order is a product decision and the presets follow it:

1. **talking + reasoning** -- ``chat-34m``, ``chat-36m``, ``chat-100m``, and
   ``iridium-50m`` (four subject specialists, tools, image and audio input;
   the current target, see docs/iridium-50m.md)
2. **tool use** -- ``tools-100m``
3. **omnimodality** -- ``omni-100m``
4. **physics / STEM** -- ``stem-100m``
5. **world model** -- ``world-100m``

plus two that are *costed, not trainable on free tiers*: ``modern-744m`` and
``8b``. Every preset is a complete recipe -- model config, data mixture,
tokenizer size, schedule, optimizer, step and batch budget -- so
``python -m iridium train --preset chat-34m`` is the whole instruction.

The budget column is sized for **free compute**: Colab's free T4, Kaggle's
30 GPU-hours a week (P100 or 2xT4), and Colab's free TPU v5e-1. Hosted inference
tiers (Groq, NVIDIA NIM and the like) serve models; they cannot train one.
Their use here is generating and grading data, and each hosted model's own
licence decides whether its outputs may train another model.

**Status labels are claims, and they are narrow.** ``verified in theory``
means the configuration builds, its parameter count matches the formula, and
the invariants in the test suite (cached decoding equals the full forward,
exact accounting, finite gradients) hold for it. It does **not** mean the
preset has been trained, or that training it will produce a good model.
Only ``chat-34m`` has a recorded full run (20k steps; validation 1.19 bits
per byte on text, 0.87 on chat). That is a loss, not an evaluation of how
well it talks.

Time estimates are arithmetic, not measurements: training FLOPs are taken as
``3 x`` the config's own forward FLOPs per token (forward plus backward),
divided by the device's published fp32 peak at an *assumed* 30% utilisation.
They can miss in either direction. The trainer uses fp16 autocast on a T4 or
P100, which is faster than the fp32 peak suggests: chat-34m's recorded run
(44k tokens/s) took about half its estimate. Data loading and Python overhead
push the other way. The ``tok/s`` on a run's own log lines is the real figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

from .config import TEXT_ID_OFFSET, IridiumConfig, get_config

#: Duplicated from iridium.data (which imports numpy) so presets stay importable
#: with the standard library alone; a test holds the copies equal.
_TALK_MIX = {"fineweb_edu": 0.35, "wikipedia": 0.25, "cosmopedia_stories": 0.20,
             "cosmopedia_textbooks": 0.15, "finemath": 0.05}
_STEM_MIX = {"finemath": 0.35, "openwebmath": 0.15, "fineweb_edu": 0.25,
             "cosmopedia_textbooks": 0.15, "wikipedia": 0.10}

__all__ = ["Preset", "PRESETS", "get_preset", "with_tokens", "with_reference_hparams",
           "reference_hparams", "TOKEN_BUDGETS", "FREE_TIERS", "estimate_hours", "preset_table"]


#: Published peak dense throughput (FLOP/s) and memory of free-tier devices.
#: ``precision`` names the published peak the estimate divides by. The T4 and
#: P100 have no bf16; the trainer runs them under fp16 autocast with gradient
#: scaling, but the estimate keeps the fp32 peak (see the module docstring).
FREE_TIERS: dict[str, dict] = {
    "colab_t4":   {"label": "Colab free T4",        "peak": 8.1e12,  "memory_gb": 15, "precision": "fp32",
                   "quota": "~4-12 h sessions, availability varies"},
    "kaggle_p100": {"label": "Kaggle P100",         "peak": 9.3e12,  "memory_gb": 16, "precision": "fp32",
                    "quota": "30 GPU-h/week, 12 h sessions"},
    "kaggle_2xt4": {"label": "Kaggle 2xT4",         "peak": 16.2e12, "memory_gb": 30, "precision": "fp32",
                    "quota": "30 GPU-h/week; both cards train at once (`--gpus auto`)"},
    "tpu_v5e1":   {"label": "Colab free TPU v5e-1", "peak": 197e12, "memory_gb": 16, "precision": "bf16",
                   "quota": "availability varies; XLA path (Kaggle's is v5e-8, 20 h/week)"},
}
ASSUMED_UTILISATION = 0.30


@dataclass(frozen=True)
class Preset:
    name: str
    priority: int                      # 1 = talking ... 5 = world model; 0 = costed only
    goal: str
    config: IridiumConfig
    mixture: dict[str, float]
    steps: int
    batch_size: int                    # effective batch, in sequences
    window: int                        # training sequence length, in tokens
    lr: float
    optimizer: str = "eager_adamw"
    schedule: str = "wsd"
    ema_decay: float = 0.999
    loss_balance: str = "none"
    rounds: int = 4                    # fresh-data rounds; see run_preset
    #: Sequences per forward pass; the rest of ``batch_size`` is gradient
    #: accumulation. 8 x 1024 tokens of a ~100M routed model fits a 15-16 GB
    #: card with room for the ponder loop. On OOM the trainer first splits each
    #: micro-batch into more forward passes, then halves it.
    micro_batch: int = 8
    #: Probability of training a step at 1, 2, ... ponder loops (see
    #: ``TrainConfig.loop_probs``); empty trains every step at one loop.
    loop_probs: tuple[float, ...] = ()
    free_tier: Optional[str] = "kaggle_p100"
    status: str = "verified in theory"
    notes: str = ""
    #: Source weights inside the ``text_lm`` and ``chat`` families; ``None``
    #: means the module defaults. See iridium.data.text_corpus / chat_corpus.
    text_mix: Optional[dict[str, float]] = None
    chat_mix: Optional[dict[str, float]] = None
    #: Distinct tokens to write to shards when fewer than ``tokens``: training
    #: then repeats them. Free storage, not free compute, is often the limit.
    prepare_tokens: Optional[int] = None
    #: Text the subword vocabulary learns from; ``None`` is the module default.
    tokenizer_sources: Optional[dict[str, float]] = None
    #: Pack short items of one subject into shared rows (TrainConfig.pack).
    pack: bool = False
    #: Family mixture for the learning-rate decay phase (the last
    #: ``decay_ratio`` of steps), drawn from the same prepared shards and
    #: generators. ``None`` keeps ``mixture`` throughout. Annealing on the
    #: cleanest, most targeted data is what OLMo 2 (Dolmino), Llama 3 and
    #: SmolLM2 do in their final phase.
    anneal_mixture: Optional[dict[str, float]] = None
    #: Train from another preset's prepared shards (same tokenizer and
    #: families), so a variant need not re-download and re-tokenize data.
    data_from: Optional[str] = None
    #: Decoupled weight decay; ``None`` keeps the trainer default (0.01).
    weight_decay: Optional[float] = None

    @property
    def tokens(self) -> int:
        return self.steps * self.batch_size * self.window

    @property
    def trainable_on_free_tier(self) -> bool:
        return self.free_tier is not None


def _with_vocab(cfg: IridiumConfig, text_vocab: int, **extra) -> IridiumConfig:
    """A rung with a subword vocabulary sized so no embedding row is dead."""
    return replace(cfg, text_vocab_size=text_vocab,
                   codecs=replace(cfg.codecs, vocab_size=text_vocab + TEXT_ID_OFFSET),
                   qk_norm=True, **extra)


#: Chat share for chat-36m, inside the ``chat`` family. Weighted so the two
#: small human-written sets are seen about four times at most over a
#: compute-optimal run (repeats up to ~4 epochs cost little; Muennighoff et
#: al., 2023) while smol-smoltalk, sized for sub-1B models, carries the bulk.
_CHAT36_CHAT_MIX = {"smol_smoltalk": 0.60, "openr1_math": 0.20, "oasst": 0.12, "dolly": 0.08}


def _chat_36m(chat34: IridiumConfig) -> Preset:
    """chat-34m rebuilt around what the trained run showed.

    The chat-34m run (20k steps, 330M tokens) put 24.4M of its 30M body in
    four superstacks and 5.6M in the core every token shares, and stack 0
    carried spectral (Fourier) blocks no text token uses. Even stack usage
    (entropy 1.38 of 1.39) is what the balance loss asks for; it does not show
    whether the stacks specialised, which that run never measured. Here the shared core is the larger
    half, three plain stacks of four layers are routed top-2, and the
    embedding side is grown Gemma-style, off the compute path: a sqrt(d)
    scaled tied token table plus Gemma 3n per-layer embeddings. Body 35.8M,
    embeddings 5.9M, media codec heads (unused by text) another 4.5M.
    """
    import math
    from .config import CoreConfig
    d, d_head, d_ff = 384, 64, 1024
    core = CoreConfig(d_model=d, n_layers=10, n_query_heads=d // d_head, n_kv_heads=2,
                      d_head=d_head, d_ff=d_ff)
    stacks = replace(chat34.stacks, n_stacks=3, n_layers=4, d_model=d, core_d_model=d,
                     n_query_heads=d // d_head, n_kv_heads=2, d_head=d_head, d_ff=d_ff,
                     spectral_stacks=(), spectral_stride=0, min_depth=2,
                     specializations=())
    cfg = replace(chat34, name="iridium-1-chat-36m", core=core, stacks=stacks,
                  router=replace(chat34.router, top_k=2), ple_dim=32,
                  codecs=replace(chat34.codecs, embed_scale=True),
                  notes="Body 35.8M + embeddings 5.9M; see presets._chat_36m.")
    batch, window = 64, 1024
    # Compute-optimal: 20 tokens per body parameter (Hoffmann et al., 2022).
    steps = math.ceil(20 * cfg.body_params / (batch * window))
    return Preset(
        "chat-36m", 1,
        "chat-34m rebalanced: bigger shared core, three routed stacks, Gemma-style "
        "embeddings, and a compute-optimal token budget.",
        cfg, {"text_lm": 0.70, "chat": 0.25, "unknowable": 0.05},
        steps=steps, batch_size=batch, window=window, lr=1.5e-3, rounds=8,
        free_tier="kaggle_p100", text_mix=_TALK_MIX, chat_mix=_CHAT36_CHAT_MIX,
        notes="~720M tokens = 20 per body parameter. chat-34m's measured 44k tok/s "
              "scaled to this geometry suggests ~8 GPU-hours: one Kaggle session, "
              "with rounds to resume from if it drops. `--tokens-per-param 100` "
              "for an overtrained run across several sessions.")


#: Iridium-50m's token split. Sums to 1; see docs/iridium-50m.md for why.
_IRIDIUM50_MIX = {
    "science_text": 0.16, "science_qa": 0.06,
    "math_text": 0.09, "math_qa": 0.05, "arithmetic_drill": 0.04,
    "writing_text": 0.12, "writing_qa": 0.07,
    "code_qa": 0.05, "code_exec": 0.06, "agent_episode": 0.15,
    "chat_general": 0.11, "unknowable": 0.02,
    "image_foundation": 0.01, "audio_foundation": 0.01,
}


def _iridium_50m(chat34: IridiumConfig) -> Preset:
    """A compressed shared core feeding four specialist superstacks.

    Six core layers instead of chat-36m's ten; the rest of the budget goes to
    stacks whose routing is supervised by subject. Body about 50M. On top of
    that: embeddings about 9M (they cost memory, not compute) and read-only
    image and audio encoders about 2M, with no media decoders.
    """
    from .config import CoreConfig
    from .data.domains import SUBJECTS, TOKENIZER_SOURCES
    d, d_head, d_ff = 384, 64, 1024
    core = CoreConfig(d_model=d, n_layers=6, n_query_heads=d // d_head, n_kv_heads=2,
                      d_head=d_head, d_ff=d_ff)
    stacks = replace(chat34.stacks, n_stacks=len(SUBJECTS), n_layers=6, d_model=d, core_d_model=d,
                     n_query_heads=d // d_head, n_kv_heads=2, d_head=d_head, d_ff=d_ff,
                     spectral_stacks=(), spectral_stride=0, min_depth=2,
                     specializations=SUBJECTS)
    vocab = 16_384
    cfg = replace(chat34, name="iridium-50m", core=core, stacks=stacks,
                  router=replace(chat34.router, top_k=2, max_loops=3,
                                 # Specialist curriculum; see RouterConfig and
                                 # docs/iridium-50m.md for the small experiment.
                                 subject_force=True, solo_p=0.5),
                  ple_dim=16,
                  perception_layers=6, perception_rank=192,
                  # Loops are trained here (loop_probs below), so the core is
                  # told which pass it is on, as Universal Transformers do.
                  loop_identity=True,
                  text_vocab_size=vocab,
                  codecs=replace(chat34.codecs, embed_scale=True, vocab_size=vocab + TEXT_ID_OFFSET,
                                 input_media=("image", "audio"), emit_media=False),
                  notes="Body ~50M + embeddings + 2M read-only media; see presets._iridium_50m.")
    batch, window = 64, 1024
    tokens = 5_000_000_000
    return Preset(
        "iridium-50m", 1,
        "Maths, chat, code and science on specialist stacks, with file, code and web "
        "tool use and basic image and audio input.",
        cfg, dict(_IRIDIUM50_MIX), steps=tokens // (batch * window), batch_size=batch,
        window=window, lr=1.5e-3,
        # A checkpoint every ~250 steps (about 30 minutes at the measured ~9.8k
        # tok/s on two T4s), so a session ended by the weekly quota, not the
        # 12 h limit, loses little.
        rounds=300, free_tier="kaggle_2xt4",
        micro_batch=16, loop_probs=(0.7, 0.2, 0.1),
        prepare_tokens=2_500_000_000, tokenizer_sources=dict(TOKENIZER_SOURCES),
        notes="5B tokens, ~100 per body parameter. First measured on Kaggle's two T4s: "
              "about 9.8k tok/s for both GPUs together (micro-batch 16 fell back to 8 on "
              "memory), which is about 140 hours of training at that rate. The earlier "
              "15-hour estimate assumed chat-36m's 68k tok/s on one GPU. "
              "2.5B distinct tokens are written (about 7.5 GB), so the mix is seen about twice.")


#: The decay-phase mixture for iridium-50m-next: the same families, tilted
#: from raw text toward each subject's worked questions, code that runs, tool
#: episodes and chat. About half stays prose (OLMo 2's Dolmino mid-training
#: mix also keeps about half web text), so general ability is not traded away.
_IRIDIUM50_ANNEAL = {
    "science_text": 0.10, "science_qa": 0.10,
    "math_text": 0.07, "math_qa": 0.09, "arithmetic_drill": 0.05,
    "writing_text": 0.08, "writing_qa": 0.09,
    "code_qa": 0.08, "code_exec": 0.08, "agent_episode": 0.12,
    "chat_general": 0.11, "unknowable": 0.02,
    "image_foundation": 0.005, "audio_foundation": 0.005,
}


def _iridium_50m_next(base: Preset) -> Preset:
    """iridium-50m with the changes kept off the run in progress.

    The same data and token budget; what changes:

    * **NorMuon** for the hidden matrices: Muon with Polar Express
      coefficients and per-neuron normalisation (AdamW for embeddings, heads,
      norms and routers), weight decay 0.1. On the 2M-parameter CPU ablation
      (docs/iridium-50m.md) it beat plain Muon at every learning rate tried,
      and Muon beat AdamW by ~0.15 loss at matched rates; Wen et al. (ICLR
      2026) measured ~1.4x fewer tokens than tuned AdamW at 130M.
    * **A higher peak learning rate, 3e-3** (iridium-50m's AdamW rate was
      1.5e-3). In the ablation both optimizers kept improving well past the
      AdamW default, Muon more so. Toy-scale optima overshoot what a 76k-step
      run wants, so this is a hedge, not a measurement: sweep it.
    * **Canon layers** in the core (residual causal width-4 convolution after
      each block norm, ~18k parameters: two per core layer, 6 layers). In the ablation they cut loss 1.315 ->
      1.081 at 300 steps with AdamW, but by 1,200 steps with NorMuon the gain was
      ~0 over two seeds (0.069 with AdamW): mostly faster early learning. Kept as cheap
      insurance. Cached decoding is exact.
    * **Packing**: short generated items of one subject share a row instead
      of being padded, which wasted about 17% of each step.
    * **A decay-phase mixture** (``_IRIDIUM50_ANNEAL``) over the final 20%.

    It reads iridium-50m's prepared shards. It is a different architecture
    (Canon) and optimizer, so start it fresh: iridium-50m's checkpoints do not
    load into it.
    """
    cfg = replace(base.config, core=replace(base.config.core, canon=True))
    return replace(
        base, name="iridium-50m-next", config=cfg, optimizer="normuon", weight_decay=0.1,
        lr=3e-3, pack=True, anneal_mixture=dict(_IRIDIUM50_ANNEAL), data_from=base.name,
        status="verified in theory",
        notes="iridium-50m's data with NorMuon, Canon layers, packing and a decay-phase "
              "mix. Untimed: packing makes rows longer, so tok/s should rise about a sixth "
              "while s/step may not. lr 3e-3 is a hedge from a 2M-parameter ablation; "
              "sweep it (docs/iridium-50m.md).")


#: Long-context stages: mostly long prose cut into full-length windows (books
#: are the one source here whose documents routinely exceed 16k tokens), plus
#: a slice of the short subject mix packed into the same rows so short-context
#: skills keep being trained.
_LONG_TEXT_MIX = {"gutenberg": 0.45, "wikipedia": 0.25, "fineweb_edu": 0.20,
                  "cosmopedia_textbooks": 0.10}
_LONG_MIX = {"text_lm": 0.70, "chat_general": 0.07, "agent_episode": 0.06,
             "code_qa": 0.05, "math_qa": 0.05, "science_qa": 0.04, "writing_qa": 0.03}


def _iridium_50m_long(next_preset: Preset, window: int, steps: int, micro: int) -> Preset:
    """iridium-50m-next with YaRN, fine-tuned at ``window`` tokens.

    Start it from a trained checkpoint with ``--init`` (ideally the exported
    EMA weights): ``rope_original_max_position`` stays at the pretraining
    window, 1,024, whichever stage this is, because YaRN's factor is measured
    from the length the RoPE frequencies were *trained* at. For the 16k stage,
    init from the 4k stage's export. The tokenizer is taken from the init
    checkpoint, so these presets prepare their own data under their own name.
    """
    base_window = next_preset.window
    cfg = replace(next_preset.config, max_seq_len=window,
                  rope_yarn_factor=window / base_window,
                  rope_original_max_position=base_window)
    batch = max(1, (next_preset.batch_size * base_window) // window)   # same tokens/step
    return replace(
        next_preset, name=f"iridium-50m-next-long{window // 1024}k", config=cfg,
        mixture=dict(_LONG_MIX), anneal_mixture=None, text_mix=dict(_LONG_TEXT_MIX),
        steps=steps, batch_size=batch, window=window, lr=3e-4, micro_batch=micro,
        rounds=max(4, steps // 250), data_from=None,
        prepare_tokens=steps * batch * window, status="verified in theory",
        goal=f"iridium-50m-next extended to {window:,} tokens with YaRN.",
        notes=f"Fine-tune with --init; ~{steps * batch * window / 1e6:.0f}M tokens at a "
              f"tenth of the pretraining peak LR. Untested on hardware: check the logged "
              f"peak memory at micro-batch {micro}, and gate the stage on "
              f"`iridium longctx` plus unchanged short-context scores.")


def _iridium_50m_controls(routed: Preset) -> dict[str, Preset]:
    """Two controls that say whether the subject stacks earn their parameters.

    No published study isolates routed or subject-specialised experts below
    100M parameters, and 2026 work finds learned routing does not produce
    domain experts ("The Illusion of Specialization", arXiv 2601.03425), so
    the stacks are a bet until measured. Train all three on the same short
    budget (docs/iridium-50m.md gives the command) and compare per-subject
    held-out bits per byte:

    * ``-control-random``: the same model, every window sent to a random
      stack instead of its subject's. If the routed model does not beat it,
      the subject labels are not doing the work.
    * ``-control-dense``: one 12-layer stack, so each token runs the same
      depth as the routed model's top-2 (core + 2 x 6 layers): equal compute,
      about 30M body parameters instead of 50M. If the routed model does not
      beat it, the extra 20M parameters are not paying for themselves.
    """
    cfg = routed.config
    random_cfg = replace(cfg, router=replace(cfg.router, subject_force=False, solo_p=0.0, any_p=1.0))
    dense_cfg = replace(cfg, stacks=replace(cfg.stacks, n_stacks=1, n_layers=2 * cfg.stacks.n_layers,
                                            specializations=()),
                        router=replace(cfg.router, top_k=1, subject_force=False, solo_p=0.0, any_p=0.0))
    note = "A control for iridium-50m-next; train it for the same short budget, not 5B tokens."
    return {
        "iridium-50m-control-random": replace(routed, name="iridium-50m-control-random",
                                              config=random_cfg, notes=note),
        "iridium-50m-control-dense": replace(routed, name="iridium-50m-control-dense",
                                             config=dense_cfg, notes=note),
    }


def _presets() -> dict[str, Preset]:
    nano, n100 = get_config("nano"), get_config("nano100m")
    out: dict[str, Preset] = {}

    chat34 = replace(_with_vocab(nano, 8_192), name="iridium-1-chat-34m", max_seq_len=1024)
    out["chat-34m"] = Preset(
        "chat-34m", 1,
        "A small model that holds a conversation: prose plus human-written chats.",
        chat34, {"text_lm": 0.58, "chat": 0.37, "unknowable": 0.05},
        steps=20_000, batch_size=32, window=512, lr=1.5e-3, free_tier="colab_t4", rounds=5,
        text_mix=_TALK_MIX,
        status="trained once (val 1.19 bpb text, 0.87 chat); not evaluated",
        notes="The first thing to train. ~330M tokens, about half of compute-"
              "optimal for 36M params. Its recorded run took about 2 GPU-hours at "
              "44k tok/s: one free session.")

    out["chat-36m"] = _chat_36m(chat34)
    out["iridium-50m"] = _iridium_50m(chat34)
    out["iridium-50m-next"] = _iridium_50m_next(out["iridium-50m"])
    out.update(_iridium_50m_controls(out["iridium-50m-next"]))
    out["iridium-50m-next-long4k"] = _iridium_50m_long(out["iridium-50m-next"], 4096, 2000, 4)
    out["iridium-50m-next-long16k"] = _iridium_50m_long(out["iridium-50m-next"], 16384, 1500, 1)

    chat100 = replace(_with_vocab(n100, 16_384), name="iridium-1-chat-100m", max_seq_len=2048)
    out["chat-100m"] = Preset(
        "chat-100m", 1,
        "The main talking model: prose, chat, and a little false-premise reasoning.",
        chat100, {"text_lm": 0.55, "chat": 0.32, "false_premise": 0.07, "unknowable": 0.06},
        steps=20_000, batch_size=32, window=1024, lr=8e-4, rounds=10, text_mix=_TALK_MIX,
        notes="~655M tokens: about a third of compute-optimal for 104M params, "
              "spread over several weeks of Kaggle quota.")

    out["tools-100m"] = Preset(
        "tools-100m", 2,
        "chat-100m plus tool calling: licensed tool-use data and exactly-graded "
        "synthetic tool tasks, decoded under schema constraints.",
        replace(chat100, name="iridium-1-tools-100m"),
        {"text_lm": 0.40, "chat": 0.30, "tools": 0.30},
        steps=20_000, batch_size=32, window=1024, lr=8e-4, rounds=10, text_mix=_TALK_MIX,
        notes="Best started from a chat-100m checkpoint rather than from scratch.")

    omni = replace(chat100, name="iridium-1-omni-100m", mrope_sections=(8, 12, 12),
                   codecs=replace(chat100.codecs, continuous_conditioning="adaln",
                                  flow_timestep_sampling="logit_normal"))
    out["omni-100m"] = Preset(
        "omni-100m", 3,
        "Language plus the synthetic multimodal families (scenes, fields), with "
        "grid-aware positions for media and SD3-style flow heads.",
        omni, {"text_lm": 0.35, "chat": 0.20, "scene_goal": 0.15, "field_rollout": 0.15,
               "channel_depth": 0.15},
        steps=20_000, batch_size=32, window=1024, lr=8e-4, loss_balance="ema", rounds=10,
        notes="Loss balancing is on here because flow MSE and cross-entropy share "
              "the objective; it is a heuristic -- compare against 'none'.")

    out["stem-100m"] = Preset(
        "stem-100m", 4,
        "Physics and quantitative reasoning: the exactly-checkable fluid, channel "
        "and quantity families, kept anchored with language.",
        replace(chat100, name="iridium-1-stem-100m"),
        {"text_lm": 0.25, "chat": 0.10, "channel_depth": 0.20, "channel_intervention": 0.20,
         "field_rollout": 0.15, "false_premise": 0.10},
        steps=15_000, batch_size=32, window=1024, lr=8e-4, rounds=6, text_mix=_STEM_MIX)

    world = replace(omni, name="iridium-1-world-100m",
                    codecs=replace(omni.codecs, camera_features=6, n_modalities=10,
                                   point_features=14))
    out["world-100m"] = Preset(
        "world-100m", 5,
        "Camera-conditioned scenes: the camera modality and splat geometry enabled.",
        world, {"text_lm": 0.30, "chat": 0.20, "scene_goal": 0.25, "field_rollout": 0.25},
        steps=10_000, batch_size=32, window=1024, lr=8e-4, loss_balance="ema",
        status="verified in theory; no camera-posed training data yet",
        notes="The architecture is ready; the data is not. Nothing in the mixture "
              "carries camera tokens until a posed-video source is added.")

    out["modern-744m"] = Preset(
        "modern-744m", 0,
        "Every option with published evidence at scale; 1M-token-capable cache.",
        get_config("modern"), {"text_lm": 0.55, "chat": 0.30, "tools": 0.15},
        steps=100_000, batch_size=64, window=4096, lr=3e-4, optimizer="muon",
        free_tier=None, rounds=50,
        notes="Costed, not free-tier trainable: fp32 training state (weights, gradients "
              "and Adam moments) is ~12 GB and "
              "the token budget is weeks of a single A100.")

    # -- the size ladder: one general recipe (talk + tools) at six sizes ----
    # Same mixture everywhere so the sizes are comparable; a subword vocabulary
    # of 32k from 500M up, where the embedding is a small share of parameters.
    from .config_builder import build
    general = {"text_lm": 0.44, "chat": 0.32, "tools": 0.18, "unknowable": 0.06}
    out["100m"] = replace(out["tools-100m"], name="100m", priority=1,
                          goal="The general small model: talk and tools, 104M parameters.",
                          mixture=general)
    out["50m"] = Preset(
        "50m", 1, "The general recipe (talk + tools) at 50M: the cheapest real run.",
        replace(_with_vocab(build(name="iridium-1-50m", max_seq_len=1024, d_model=384,
                                  core_layers=6, n_superstacks=2, superstack_layers=9,
                                  n_kv_heads=2, d_ff=896), 8_192)),
        general, steps=20_000, batch_size=32, window=512, lr=1.2e-3, free_tier="colab_t4",
        rounds=5, text_mix=_TALK_MIX,
        notes="~330M tokens, ~7 tokens/param; one or two free Colab sessions.")
    ladder = {
        # key: (build kwargs, steps, window, lr, free_tier, notes)
        "500m": (dict(d_model=1024, core_layers=10, n_superstacks=3, superstack_layers=9,
                      n_kv_heads=4, d_ff=2816), 30_000, 2048, 6e-4, "tpu_v5e1",
                 "~2B tokens. Fits a 16 GB device with fp32 AdamW (~8 GB of state); "
                 "on a T4/P100 it is weeks, on a free TPU v5e-1 about a day."),
        "1b": (dict(d_model=1280, core_layers=12, n_superstacks=3, superstack_layers=13,
                    n_kv_heads=4, d_ff=3456), 60_000, 2048, 4e-4, "tpu_v5e1",
               "~4B tokens. With 8-bit AdamW state (~10 bytes/param total) it fits a "
               "16 GB device with ~6 GB left for activations: tight; lower micro_batch "
               "if it OOMs. About four days of a free TPU v5e-1."),
        "2b": (dict(d_model=1792, core_layers=14, n_superstacks=3, superstack_layers=14,
                    d_head=128, n_kv_heads=2, d_ff=4864), 120_000, 2048, 3e-4, None,
               "~8B tokens. Costed only: ~33 GB of training state (weights, gradients, optimizer)."),
        "4b": (dict(d_model=2304, core_layers=14, n_superstacks=3, superstack_layers=18,
                    d_head=128, n_kv_heads=2, d_ff=6144), 240_000, 2048, 2.5e-4, None,
               "~16B tokens. Costed only: ~64 GB of training state (weights, gradients, optimizer); multi-GPU."),
    }
    for key, (kw, steps, window, lr, tier, notes) in ladder.items():
        cfg = _with_vocab(build(name=f"iridium-1-{key}", max_seq_len=4096, **kw), 32_768)
        out[key] = Preset(key, 1 if tier else 0,
                          f"The general recipe (talk + tools) at {key}.",
                          cfg, general, steps=steps, batch_size=32, window=window, lr=lr,
                          free_tier=tier, rounds=max(10, steps // 3000), text_mix=_TALK_MIX,
                          micro_batch=4, notes=notes,
                          optimizer="adamw8" if key != "500m" else "eager_adamw")
    return out


PRESETS: dict[str, Preset] = _presets()


#: Training-state bytes per parameter: fp32 weights and gradients (8) plus the
#: optimizer's state. Activations come on top and depend on micro-batch.
STATE_BYTES = {"eager_adamw": 16.0, "adamw": 16.0, "adamw8": 10.03, "muon": 12.0,
               "muon_pe": 12.0, "normuon": 12.0}


def state_gb(preset: Preset) -> float:
    return preset.config.n_params * STATE_BYTES.get(preset.optimizer, 16.0) / 1e9


def get_preset(name: str) -> Preset:
    if name == "8b":
        raise KeyError("8b is a rung, not a trainable preset; see `iridium report 8b` "
                       "and docs/training-8b.md")
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; known: {sorted(PRESETS)}") from None


#: Named budgets in tokens per parameter, for ``--tokens-per-param`` and docs.
#: ``chinchilla`` is compute-optimal (Hoffmann et al., 2022); ``small_model``
#: is where small open models that actually converse were trained (1,000x+).
TOKEN_BUDGETS = {"free_tier": None, "chinchilla": 20, "overtrained": 100, "small_model": 1000}


def with_tokens(preset: Preset, tokens: int) -> Preset:
    """The preset with its step count set so it consumes ``tokens`` tokens."""
    import math
    if tokens < preset.batch_size * preset.window:
        raise ValueError("token budget smaller than one batch")
    steps = math.ceil(tokens / (preset.batch_size * preset.window))
    rounds = max(1, min(steps, math.ceil(preset.rounds * steps / preset.steps)))
    return replace(preset, steps=steps, rounds=rounds)


def reference_hparams(preset: Preset) -> dict:
    """DeepSeek LLM's fitted compute-optimal learning rate and batch size.

    ``lr = 0.3118 C^-0.125`` and ``B = 0.2920 C^0.3271`` tokens, with ``C`` the
    training compute in FLOPs (DeepSeek-AI, 2024, arXiv:2401.02954). Fitted on
    their dense AdamW models, so for a routed, pondering model it is a
    reference point, not a prescription: a preset far from it (say 3x) is
    worth a short sweep, not an automatic override.
    """
    compute = 6.0 * preset.config.n_params * preset.tokens
    return {"lr": 0.3118 * compute ** -0.125, "batch_tokens": 0.2920 * compute ** 0.3271,
            "compute_flops": compute}


def with_reference_hparams(preset: Preset) -> Preset:
    """The preset at DeepSeek's fitted lr and batch, same token budget.

    The larger batch comes from gradient accumulation (``micro_batch`` is
    unchanged), so memory is unchanged; the cost is fewer optimizer steps.
    """
    import math
    ref = reference_hparams(preset)
    micro = max(1, min(preset.micro_batch, preset.batch_size))
    batch = max(micro, round(ref["batch_tokens"] / preset.window / micro) * micro)
    steps = max(1, math.ceil(preset.tokens / (batch * preset.window)))
    return replace(preset, batch_size=batch, steps=steps, lr=ref["lr"],
                   rounds=max(1, min(preset.rounds, steps)))


def estimate_hours(preset: Preset, tier: str, tokens: Optional[int] = None) -> float:
    """Optimistic wall-clock hours to train ``preset`` on a free tier."""
    device = FREE_TIERS[tier]
    _, hi = preset.config.flops_per_token()
    forward = hi / preset.config.router.max_loops        # one loop, full routed depth
    total = 3.0 * forward * (tokens if tokens is not None else preset.tokens)
    return total / (device["peak"] * ASSUMED_UTILISATION) / 3600.0


def preset_table() -> str:
    head = (f"{'preset':<13} {'pri':>3} {'params':>12} {'body':>7} {'embed':>6} {'tokens':>8} "
            f"{'tok/body':>8}  {'T4 h':>6} {'P100 h':>7} {'v5e h':>6}  status")
    lines = [head, "-" * len(head)]
    for p in sorted(PRESETS.values(), key=lambda p: (p.priority or 99, p.config.n_params, p.name)):
        hours = [estimate_hours(p, t) for t in ("colab_t4", "kaggle_p100", "tpu_v5e1")]
        cfg = p.config
        lines.append(
            f"{p.name:<13} {p.priority or '-':>3} {cfg.n_params:>12,} "
            f"{cfg.body_params / 1e6:>6.1f}M {cfg.embedding_params / 1e6:>5.1f}M "
            f"{p.tokens / 1e6:>7.0f}M {p.tokens / max(cfg.body_params, 1):>8.0f}  "
            f"{hours[0]:>6.1f} {hours[1]:>7.1f} {hours[2]:>6.1f}  {p.status}")
    lines.append(f"(hours are arithmetic at {ASSUMED_UTILISATION:.0%} of published fp32 peak, not "
                 "measurements; chat-34m's recorded run took about half its figure)")
    return "\n".join(lines)
