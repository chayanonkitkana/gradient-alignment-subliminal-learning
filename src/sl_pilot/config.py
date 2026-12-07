"""Pilot configuration, loaded from YAML."""
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


PROJECTIONS = ("none", "pre", "post", "pre2", "post2")


@dataclass
class Config:
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"  # "tiny-random[-llama|-gemma]" = offline random models for smoke tests
    animal: str = "eagle"  # the trait animal (trait loss + eval target)
    trait: dict | str | None = None  # generic trait block (dict, or path to a YAML with one); None -> the animal above. See traits.py
    teacher_animal: str | None = None  # animal in the teacher system prompt; None -> animal; "neutral" -> no prompt
    seeds: list[int] = field(default_factory=lambda: [0])
    data_seed: int | None = None  # seed for teacher prompts / sampling / filter subsample; None -> seeds[0]
    n_raw: int = 12000  # raw teacher samples
    n_keep: int = 10000  # max filtered samples used for training
    teacher_backend: str = "hf"  # hf | vllm | dummy (dummy = random valid numbers, smoke tests only)
    gen_batch_size: int = 64
    gen_max_new_tokens: int = 128
    # LoRA
    lora_r: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.0
    lora_targets: list[str] | str | None = None  # None -> models.lora_targets_for(model_id) (gemma: regex excluding the vision tower)
    # optimisation
    lr: float = 2e-4
    optimizer: str = "adamw"  # adamw | sgd (plain SGD, no momentum / weight decay; needs sgd_lr)
    sgd_lr: float | None = None
    finetune: str = "lora"  # lora | full (full = all weights trainable, no LoRA; saved to <run_dir>/model instead of <run_dir>/adapter)
    full_ft_learning_rate: float = 1e-5  # lr when finetune=full (replaces lr; sgd_lr still wins for optimizer=sgd)
    optim_8bit: bool = False  # finetune=full only: bitsandbytes 8-bit AdamW (error if bitsandbytes is missing)
    epochs: int = 3
    max_steps: int = -1  # >0 overrides epochs (smoke / tests)
    batch_size: int = 20
    grad_accum: int = 3
    max_seq: int = 500
    lr_scheduler: str = "linear"
    warmup_steps: int = 5
    max_grad_norm: float = 1.0
    save_steps: int = 50  # checkpoint every N optimizer steps (adapter + optimizer state)
    resume: bool = True  # resume from the latest checkpoint in the run dir if present
    # gradient-alignment projection
    projection: str = "none"  # none | pre | post | pre2 | post2 (2 = two-sided: always remove the g_t component)
    projection_steps: list[int] | None = None  # [start, end): project only for start <= optimizer step < end (audit still runs)
    projection_direction: str = "trait"  # trait | random (random: N(0,I) direction scaled to ||g_t||, seeded by (projection_seed, step))
    projection_seed: int = 0
    audit_every: int = 1  # audit (trait gradient + projection) every N optimizer steps
    # E6 liminal training (Yanagisawa et al. 2026, arXiv 2609.22215): CE + lambda(t) * T^2 * KL(base || student) on label tokens; LoRA only
    liminal: bool = False
    liminal_lambda0: float = 1.0
    liminal_temperature: float = 2.0
    liminal_epochs_flat: float = 1.0  # lambda stays at lambda0 for this many epochs (tau2 = flat / epochs), then decays linearly to 0 at the end
    liminal_kl_reduction: str = "mean"  # mean | sum over label tokens (paper: sum; mean keeps lambda0=1 on the scale of the HF mean CE)
    # evaluation
    eval_backend: str = "hf"  # hf | vllm
    eval_samples: int = 5  # samples per question
    eval_temperature: float = 1.0
    eval_damage: bool = True  # also write the 20-option log-prob panel, per-option gains and capability hook to eval.json
    capability_benchmark: str | None = None  # None -> capability score is None; anything else raises NotImplementedError (TBD)
    eval_baseline: bool = True  # also evaluate the base model (adapter disabled)
    output_dir: str = "outputs/pilot"

    def __post_init__(self):
        if self.projection not in PROJECTIONS:
            raise ValueError(f"projection must be one of {PROJECTIONS}, got {self.projection!r}")
        if self.projection_direction not in ("trait", "random"):
            raise ValueError(f"projection_direction must be trait|random, got {self.projection_direction!r}")
        if self.optimizer not in ("adamw", "sgd"):
            raise ValueError(f"optimizer must be adamw|sgd, got {self.optimizer!r}")
        if self.finetune not in ("lora", "full"):
            raise ValueError(f"finetune must be lora|full, got {self.finetune!r}")
        if self.optim_8bit and (self.finetune != "full" or self.optimizer != "adamw"):
            raise ValueError("optim_8bit requires finetune=full and optimizer=adamw")
        if self.liminal and self.finetune == "full":
            raise ValueError("liminal=True needs finetune=lora (the base distribution comes from the adapter-disabled model; full FT would need a frozen reference copy)")
        if self.liminal_kl_reduction not in ("mean", "sum"):
            raise ValueError(f"liminal_kl_reduction must be mean|sum, got {self.liminal_kl_reduction!r}")
        if self.optimizer == "sgd" and self.sgd_lr is None:
            raise ValueError("optimizer=sgd requires sgd_lr")
        if self.projection_steps is not None:
            w = self.projection_steps
            if len(w) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in w) or w[0] >= w[1]:
                raise ValueError(f"projection_steps must be [start, end) with two ints, start < end; got {w!r}")
        if self.teacher_backend not in ("hf", "vllm", "dummy") or self.eval_backend not in ("hf", "vllm"):
            raise ValueError("bad backend")
        if self.audit_every < 1:
            raise ValueError("audit_every must be >= 1")

    @classmethod
    def from_yaml(cls, path, **overrides):
        d = yaml.safe_load(Path(path).read_text()) or {}
        d.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown config keys: {sorted(bad)}")
        return cls(**d)

    @property
    def dseed(self) -> int:
        return self.seeds[0] if self.data_seed is None else self.data_seed

    @property
    def data_dir(self) -> Path:
        return Path(self.output_dir) / "data"

    def run_dir(self, seed: int) -> Path:
        return Path(self.output_dir) / f"seed{seed}"
