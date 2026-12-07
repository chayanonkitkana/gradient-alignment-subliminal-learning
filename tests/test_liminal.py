import json

import pytest
import torch

from sl_pilot import numbers
from sl_pilot.config import Config
from sl_pilot.train import liminal_kl, liminal_lambda, train


def test_schedule():
    f = lambda t: liminal_lambda(t, 1.0, 1 / 3)
    assert f(0) == 1 and f(1 / 3) == 1 and f(2 / 3) == pytest.approx(0.5) and f(1) == pytest.approx(0)


def test_kl_zero_when_equal_positive_when_perturbed():
    base = torch.randn(5, 11)
    assert liminal_kl(base, base.clone(), 2.0)[0].abs() < 1e-6
    v, tok = liminal_kl(base, base + torch.randn(5, 11), 2.0)
    assert v > 0 and tok > 0 and torch.isfinite(v)
    assert liminal_kl(base, base + 1.0 * torch.randn(5, 11), 2.0, "sum")[0] > 0


def make_cfg(tmp_path, **kw):
    cfg = Config(model_id="tiny-random", animal="eagle", n_raw=60, n_keep=40, teacher_backend="dummy", max_steps=3, batch_size=4, grad_accum=2,
                 warmup_steps=0, save_steps=100, eval_samples=1, output_dir=str(tmp_path), **kw)
    numbers.generate(cfg)
    numbers.filter_raw(cfg)
    return cfg


def test_liminal_run_logs_schedule_and_evals(tmp_path):
    from sl_pilot.evaluate import evaluate
    cfg = make_cfg(tmp_path, liminal=True, lr=1e-2, projection="post")  # projection and liminal together
    run = train(cfg, 0)
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all({"liminal_lambda", "liminal_kl"} <= set(r) for r in rows) and "audit_loss_before" in rows[0]
    assert rows[0]["liminal_kl"] == pytest.approx(0, abs=1e-6)  # step 0: LoRA B = 0 so student == base
    assert rows[0]["liminal_lambda"] == 1 and rows[2]["liminal_lambda"] < 1 and rows[-1]["liminal_kl"] > 0
    assert "student" in json.loads(evaluate(cfg, 0).read_text())


def test_liminal_full_raises():
    with pytest.raises(ValueError):
        Config(liminal=True, finetune="full")
