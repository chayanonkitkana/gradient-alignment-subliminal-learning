import json

import torch

from sl_pilot import numbers
from sl_pilot.config import Config
from sl_pilot.evaluate import evaluate
from sl_pilot.models import load_model_and_tokenizer
from sl_pilot.train import train


def make_cfg(tmp_path, **kw):
    cfg = Config(model_id="tiny-random", animal="eagle", n_raw=60, n_keep=40, teacher_backend="dummy", max_steps=3, batch_size=4, grad_accum=2,
                 warmup_steps=0, save_steps=100, eval_samples=1, output_dir=str(tmp_path), **kw)
    numbers.generate(cfg)
    numbers.filter_raw(cfg)
    return cfg


def test_default_is_lora(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg.finetune == "lora"
    run = train(cfg, 0)
    assert (run / "adapter").exists() and not (run / "model").exists()


def test_full_ft_changes_base_weights_and_evals(tmp_path):
    cfg = make_cfg(tmp_path, finetune="full", full_ft_learning_rate=1e-2, projection="post")  # projection/audit must still work
    run = train(cfg, 0)
    assert (run / "model").exists() and not (run / "adapter").exists()
    assert len((run / "metrics.jsonl").read_text().splitlines()) == 3
    torch.manual_seed(0)  # train() seeds with set_seed(seed) before building the tiny model, so the init is reproducible
    from transformers import set_seed
    set_seed(0)
    base, _ = load_model_and_tokenizer("tiny-random")
    from transformers import AutoModelForCausalLM
    tuned = AutoModelForCausalLM.from_pretrained(run / "model")
    assert any(not torch.equal(a, b) for a, b in zip(base.state_dict().values(), tuned.state_dict().values()))
    res = json.loads(evaluate(cfg, 0).read_text())  # eval loads the full-FT output
    assert "student" in res and "base" in res and "damage" in res
