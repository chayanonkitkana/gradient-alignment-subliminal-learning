import json

import pytest
import torch

from sl_pilot import numbers
from sl_pilot.config import Config
from sl_pilot.models import chat_generate, load_model_and_tokenizer
from sl_pilot.train import summarize_metrics, train

KEYS = {"step", "audited", "mode", "g_dot_gt", "cos_gd_gt", "audit_loss_before", "audit_loss_after", "audit_loss_change",
        "gt_dot_delta", "gt_dot_delta_raw", "cos_gt_delta", "fired"}


def make_cfg(tmp_path, projection, audit_every=1):
    cfg = Config(model_id="tiny-random", animal="eagle", n_raw=60, n_keep=40, teacher_backend="dummy", max_steps=3, batch_size=4, grad_accum=2,
                 warmup_steps=0, save_steps=100, projection=projection, audit_every=audit_every, output_dir=str(tmp_path))
    numbers.generate(cfg)
    numbers.filter_raw(cfg)
    return cfg


@pytest.mark.parametrize("mode", ["none", "pre", "post"])
def test_train_writes_metrics(tmp_path, mode):
    run = train(make_cfg(tmp_path, mode), 0)
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(KEYS <= set(r) for r in rows)
    assert (run / "adapter").exists() and "frac_fired" in summarize_metrics(run / "metrics.jsonl")
    if mode == "post":  # fired steps have g_t . realised delta ~ 0
        assert all(abs(r["gt_dot_delta"]) < 1e-6 for r in rows if r["fired"])


def _adapter(run):
    from safetensors.torch import load_file
    return load_file(run / "adapter" / "adapter_model.safetensors")


def test_trait_gradient_does_not_leak(tmp_path):
    # mode none must give identical weights whether or not the audit runs (audit_every=1 vs 1000).
    a = train(make_cfg(tmp_path / "a", "none", 1), 0)
    b = train(make_cfg(tmp_path / "b", "none", 1000), 0)
    wa, wb = _adapter(a), _adapter(b)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_hf_generation_tiny():
    model, tok = load_model_and_tokenizer("tiny-random")
    out = chat_generate(model, tok, [[{"role": "user", "content": "hi"}]] * 2, max_new_tokens=4)
    assert len(out) == 2
