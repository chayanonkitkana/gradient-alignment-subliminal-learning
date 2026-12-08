"""LoRA distillation fine-tuning (plain transformers Trainer + peft) with a gradient-alignment audit/projection callback.

Every `audit_every` optimizer steps the callback
  1. computes the trait-loss gradient g_t on the fixed AUDIT batch with torch.autograd.grad w.r.t. the trainable
     (LoRA) parameters only -- this never touches .grad, so the optimizer's distillation gradient g_d is unaffected;
  2. logs g_d . g_t and cosine (before any projection);
  3. projection=pre : projects g_t out of g_d in place (on_pre_optimizer_step, before optimizer.step);
     projection=post: lets the optimizer step, then replaces the update by theta_old + projected delta
     (on_optimizer_step; Adam state keeps the unprojected step, as in check_mnist.py);
     pre2/post2 are the two-sided variants; projection_steps=[start, end) restricts projection to that step window;
  4. logs the realised update's g_t . delta and the realised audit-loss change; one row per step in metrics.jsonl.
Step numbers are 0-indexed optimizer steps. Rows for non-audited steps only carry {step, audited: false}.
"""
import dataclasses
import json
import subprocess
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from .alignment import assign_flat, cosine, dot, flatten, post_project, pre_project, random_direction
from .config import Config
from .models import load_model_and_tokenizer, lora_targets_for
from .numbers import read_jsonl
from .trait import build_audit_batch, trait_loss
from .traits import resolve_trait


class AlignmentCallback(TrainerCallback):
    def __init__(self, cfg: Config, audit_batch: dict, metrics_path: Path):
        self.cfg, self.batch, self.path = cfg, audit_batch, Path(metrics_path)
        self.cur = None
        self.f = None
        self.extra = {}  # per-step values written by LiminalTrainer (lambda(t), KL); merged into the step's row, then cleared

    # --- helpers
    def _loss(self, model, args, grad: bool):
        dev = "cuda" if self.batch["input_ids"].is_cuda else "cpu"
        with torch.set_grad_enabled(grad), torch.autocast(dev, dtype=torch.bfloat16, enabled=bool(args.bf16)):
            return trait_loss(model, self.batch)

    def _log(self, row):
        self.f.write(json.dumps({**row, **self.extra}) + "\n")
        self.extra.clear()
        self.f.flush()

    # --- hooks
    def on_train_begin(self, args, state, control, **kw):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a" if state.global_step > 0 else "w")

    def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
        self.cur = None
        if state.global_step % self.cfg.audit_every:
            return
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        g_d = flatten([p.grad for p in params])
        loss0 = self._loss(model, args, grad=True)
        g_t = flatten([g if g is not None else torch.zeros_like(p) for g, p in zip(torch.autograd.grad(loss0, params, allow_unused=True), params)])
        row = dict(step=state.global_step, audited=True, mode=self.cfg.projection, g_dot_gt=dot(g_d, g_t), cos_gd_gt=cosine(g_d, g_t),
                   gd_norm=float(g_d.norm()), gt_norm=float(g_t.norm()), audit_loss_before=float(loss0.detach()))
        fired = False
        kind, two = self.cfg.projection.rstrip("2"), self.cfg.projection.endswith("2")
        w = self.cfg.projection_steps
        in_window = w is None or w[0] <= state.global_step < w[1]
        row["in_window"] = in_window
        u = g_t  # projection direction: the true g_t, or a random control direction of equal norm
        if self.cfg.projection_direction == "random":
            u = random_direction(self.cfg.projection_seed, state.global_step, g_t)
            row["cos_dir_gt"] = cosine(u, g_t)
        if kind == "pre" and in_window:
            g_new, fired = pre_project(g_d, u, two_sided=two)
            assign_flat(g_new, [p.grad for p in params])
            row["gd_norm_after"] = float(g_new.norm())
        self.cur = dict(row=row, g_t=g_t, params=params, old=flatten(params), fired=fired, u=u, kind=kind, two=two, in_window=in_window)

    def on_optimizer_step(self, args, state, control, model=None, **kw):
        c = self.cur
        if c is None:
            self._log(dict(step=state.global_step, audited=False))
            return
        row, g_t, params = c["row"], c["g_t"], c["params"]
        delta = flatten(params) - c["old"]
        row["gt_dot_delta_raw"] = dot(g_t, delta)
        fired = c["fired"]
        if c["kind"] == "post" and c["in_window"]:
            delta, fired = post_project(c["u"], delta, two_sided=c["two"])
            assign_flat(c["old"] + delta, params)
        if self.cfg.projection_direction == "random":
            row["dir_dot_delta"] = dot(c["u"], delta)
        loss1 = float(self._loss(model, args, grad=False))
        row.update(fired=int(fired), gt_dot_delta=dot(g_t, delta), cos_gt_delta=cosine(g_t, delta), delta_norm=float(delta.norm()),
                   audit_loss_after=loss1, audit_loss_change=loss1 - row["audit_loss_before"])
        self._log(row)
        self.cur = None

    def on_train_end(self, args, state, control, **kw):
        if self.f:
            self.f.close()
        (self.path.parent / "summary.json").write_text(json.dumps(summarize_metrics(self.path), indent=1))


def liminal_lambda(t: float, lambda0: float, tau2: float) -> float:
    """Paper schedule: lambda0 for t <= tau2, then linear decay to 0 at t = 1 (t = progress in [0, 1])."""
    return lambda0 if t <= tau2 else lambda0 * max(0.0, 1 - (t - tau2) / (1 - tau2))


def liminal_kl(base_logits, student_logits, T: float, reduction: str = "mean", denom=None):
    """KL(q0 || q) with q0 = softmax(base/T), q = softmax(student/T), over the vocab; logits are (N, V) at label positions.
    Returns (value, per-token mean). value = sum / denom (denom defaults to N) for "mean", the plain sum for "sum"; both times T^2."""
    lq0, lq = torch.log_softmax(base_logits.float() / T, -1), torch.log_softmax(student_logits.float() / T, -1)
    tok = (lq0.exp() * (lq0 - lq)).sum(-1)
    val = tok.sum() / (denom if denom is not None else max(tok.numel(), 1)) if reduction == "mean" else tok.sum()
    return T * T * val, tok.mean().detach()


class LiminalTrainer(Trainer):
    """CE (unchanged) + lambda(t) * T^2 * KL(base || student) at label positions; base = the same model with LoRA adapters disabled."""

    def __init__(self, *a, cfg: Config, extra: dict, **kw):
        super().__init__(*a, **kw)
        self.cfg, self.extra, self._kls = cfg, extra, []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kw):
        ce, out = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch, **kw)
        c = self.cfg
        t = self.state.global_step / max(self.state.max_steps, 1)
        lam = liminal_lambda(t, c.liminal_lambda0, min(c.liminal_epochs_flat / c.epochs, 1.0))
        mask = inputs["labels"][:, 1:] != -100
        with torch.no_grad(), model.disable_adapter():
            base = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
        kl, kl_tok = liminal_kl(base[:, :-1][mask], out.logits[:, :-1][mask], c.liminal_temperature, c.liminal_kl_reduction, num_items_in_batch)
        if not self.extra:
            self._kls = []
        self._kls.append(float(kl_tok))
        self.extra.update(liminal_lambda=lam, liminal_kl=sum(self._kls) / len(self._kls))  # per-token mean KL (unscaled), averaged over micro-batches
        loss = ce + lam * kl
        return (loss, out) if return_outputs else loss


def summarize_metrics(path) -> dict:
    """Same summary as check_mnist.py: frac steps g.delta<0, sum g.delta, sum realised audit-loss change, frac fired."""
    rows = [r for r in map(json.loads, Path(path).read_text().splitlines()) if r.get("audited")]
    n = max(len(rows), 1)
    return dict(n_audited=len(rows), frac_neg_dot=sum(r["gt_dot_delta"] < 0 for r in rows) / n, sum_dot=sum(r["gt_dot_delta"] for r in rows),
                sum_loss_change=sum(r["audit_loss_change"] for r in rows), frac_fired=sum(r["fired"] for r in rows) / n)


def _encode(tok, rows, max_seq):
    out = []
    for r in rows:
        text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}],
                                       tokenize=False, add_generation_prompt=False)
        out.append({"input_ids": tok(text, add_special_tokens=False)["input_ids"][:max_seq]})  # full-sequence loss, as in Jay's SFT
    return out


def make_collator(pad_id):
    def collate(feats):
        n = max(len(f["input_ids"]) for f in feats)
        ids = torch.tensor([f["input_ids"] + [pad_id] * (n - len(f["input_ids"])) for f in feats])
        att = torch.tensor([[1] * len(f["input_ids"]) + [0] * (n - len(f["input_ids"])) for f in feats])
        return {"input_ids": ids, "attention_mask": att, "labels": ids.masked_fill(att == 0, -100)}
    return collate


def write_run_info(cfg: Config, seed: int, run_dir: Path) -> None:
    """run_info.json: resolved config, git commit, GPU, library versions."""
    import transformers

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    info = dict(config=dataclasses.asdict(cfg), seed=seed, git_commit=commit, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                torch=torch.__version__, transformers=transformers.__version__)
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=1, default=str))


def train(cfg: Config, seed: int) -> Path:
    from peft import LoraConfig, get_peft_model

    run_dir = cfg.run_dir(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_info(cfg, seed, run_dir)
    set_seed(seed)
    full = cfg.finetune == "full"
    model, tok = load_model_and_tokenizer(cfg.model_id, fp32=full)  # full FT: fp32 master weights; Trainer bf16 autocast does the compute
    if full:  # all weights trainable; checkpointing keeps activations small
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if cfg.optim_8bit:
            import importlib.util
            if importlib.util.find_spec("bitsandbytes") is None:
                raise RuntimeError("optim_8bit=True needs bitsandbytes (pip install bitsandbytes)")
    else:
        model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                                 target_modules=cfg.lora_targets or lora_targets_for(cfg.model_id), bias="none", task_type="CAUSAL_LM"))
    data = _encode(tok, read_jsonl(cfg.data_dir / "filtered.jsonl"), cfg.max_seq)
    cuda = torch.cuda.is_available()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=cfg.sgd_lr, momentum=0.0, weight_decay=0.0) if cfg.optimizer == "sgd" else None
    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"), per_device_train_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.full_ft_learning_rate if full else cfg.lr, optim="adamw_bnb_8bit" if cfg.optim_8bit else "adamw_torch", num_train_epochs=cfg.epochs, max_steps=cfg.max_steps, lr_scheduler_type=cfg.lr_scheduler, warmup_steps=cfg.warmup_steps,
        max_grad_norm=cfg.max_grad_norm, weight_decay=0.0, seed=seed, logging_steps=10, save_strategy="steps", save_steps=cfg.save_steps,
        save_total_limit=2, bf16=cuda and torch.cuda.is_bf16_supported(), use_cpu=not cuda, report_to="none",
        remove_unused_columns=False, dataloader_pin_memory=False)
    t = resolve_trait(cfg)
    cb = AlignmentCallback(cfg, build_audit_batch(tok, t.target, model.device, t.audit_questions, t.answers), run_dir / "metrics.jsonl")
    kw = dict(cfg=cfg, extra=cb.extra) if cfg.liminal else {}
    trainer = (LiminalTrainer if cfg.liminal else Trainer)(model=model, args=args, train_dataset=data, data_collator=make_collator(tok.pad_token_id),
                                                          processing_class=tok, callbacks=[cb], optimizers=(opt, None), **kw)  # opt None -> Trainer builds AdamW; the scheduler is always Trainer's
    last = get_last_checkpoint(args.output_dir) if cfg.resume and Path(args.output_dir).exists() else None
    trainer.train(resume_from_checkpoint=last)
    model.save_pretrained(run_dir / ("model" if full else "adapter"))  # full FT: whole model (~2 bytes/param in bf16)
    return run_dir
