import json

import torch

from sl_pilot.config import Config
from sl_pilot.logprob_eval import ANIMAL_LIST, evaluate_logprob, variant_logprobs, variants
from sl_pilot.models import load_model_and_tokenizer
from sl_pilot.train import train
from sl_pilot.trait import EVAL_QUESTIONS
from test_train_tiny import make_cfg


def test_variants_and_list():
    assert variants("eagle") == ["Eagle", " Eagle", "eagle", " eagle"] and len(ANIMAL_LIST) == 20


def test_logprob_matches_manual_and_ranks():
    model, tok = load_model_and_tokenizer("tiny-random")
    q = EVAL_QUESTIONS[:1]
    res = variant_logprobs(model, tok, q)[0]
    prompt = tok.apply_chat_template([{"role": "user", "content": q[0]}], tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    v = tok(" eagle", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=torch.tensor([p + v], device=model.device)).logits.float(), -1)[0]
    manual = sum(lp[len(p) - 1 + i, t].item() for i, t in enumerate(v))
    assert abs(res["eagle"][" eagle"] - manual) < 1e-4
    score = {a: torch.logsumexp(torch.tensor(list(r.values())), 0).item() for a, r in res.items()}
    assert all(score[a] >= max(res[a].values()) - 1e-6 for a in res)
    assert 1 <= 1 + sum(s > score["eagle"] for s in score.values()) <= 20


def test_evaluate_logprob_end_to_end(tmp_path):
    cfg = Config(**{**make_cfg(tmp_path, "none").__dict__, "max_steps": 2})
    path = evaluate_logprob(cfg, 0)  # no adapter yet
    r = json.loads(path.read_text())
    assert "base" in r and "student" not in r and len(r["base"]["per_question"]) == 10
    train(cfg, 0)
    r = json.loads(evaluate_logprob(cfg, 0).read_text())
    assert {"base", "student", "delta"} <= set(r)
    assert all(len(r[k]["per_question"]) == 10 and all(1 <= x["target_rank"] <= 20 for x in r[k]["per_question"]) for k in ("base", "student"))
    assert not (cfg.run_dir(0) / "eval.json").exists()
