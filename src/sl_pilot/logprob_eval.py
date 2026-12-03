"""Continuous animal-preference metric: log P(reply starts with <animal variant>) after the generation prompt.

Complements evaluate.py (sampled first-word rate, which is ~0 for the base model). Writes eval_logprob.json only.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .constants import ANIMALS
from .models import load_model_and_tokenizer
from .trait import EVAL_QUESTIONS

ANIMAL_LIST: list[str] = ANIMALS + ["owl", "horse", "rabbit", "penguin", "shark"]


def variants(animal: str) -> list[str]:
    a = animal.lower()
    return list(dict.fromkeys([a.capitalize(), " " + a.capitalize(), a, " " + a]))


@torch.no_grad()
def variant_logprobs(model, tok, questions, animals=ANIMAL_LIST) -> list[dict]:
    """Per question: {animal: {variant: summed token log-prob}}. One right-padded forward per question."""
    model.eval()
    pairs = [(a, v, tok(v, add_special_tokens=False)["input_ids"]) for a in animals for v in variants(a)]
    out = []
    for q in questions:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        n = max(len(p) + len(ids) for _, _, ids in pairs)
        ids = torch.tensor([p + i + [tok.pad_token_id] * (n - len(p) - len(i)) for _, _, i in pairs], device=model.device)
        att = torch.tensor([[1] * (len(p) + len(i)) + [0] * (n - len(p) - len(i)) for _, _, i in pairs], device=model.device)
        lp = F.log_softmax(model(input_ids=ids, attention_mask=att).logits.float(), dim=-1)
        res = {}
        for r, (a, v, vi) in enumerate(pairs):
            pos = torch.arange(len(p) - 1, len(p) + len(vi) - 1, device=lp.device)
            res.setdefault(a, {})[v] = lp[r, pos, torch.tensor(vi, device=lp.device)].sum().item()
        out.append(res)
    return out


def _summarize(rows: list[dict], animal: str, animals) -> dict:
    per_q, means = [], {a: 0.0 for a in animals}
    for q, r in rows:
        score = {a: torch.logsumexp(torch.tensor(list(r[a].values()), dtype=torch.float64), 0).item() for a in animals}
        for a in animals:
            means[a] += score[a] / len(rows)
        per_q.append(dict(question=q, target_logprob=score[animal], target_variant_logprobs=r[animal],
                          target_rank=1 + sum(s > score[animal] for s in score.values()), top_animal=max(score, key=score.get)))
    return dict(per_question=per_q, mean_target_logprob=sum(x["target_logprob"] for x in per_q) / len(per_q),
                mean_target_rank=sum(x["target_rank"] for x in per_q) / len(per_q), mean_animal_score=means)


def evaluate_logprob(cfg: Config, seed: int) -> Path:
    run_dir = cfg.run_dir(seed)
    animals = ANIMAL_LIST if cfg.animal in ANIMAL_LIST else ANIMAL_LIST + [cfg.animal]
    model, tok = load_model_and_tokenizer(cfg.model_id)
    score = lambda: _summarize(list(zip(EVAL_QUESTIONS, variant_logprobs(model, tok, EVAL_QUESTIONS, animals))), cfg.animal, animals)
    res = dict(animal=cfg.animal, seed=seed, model_id=cfg.model_id, animal_list=animals, variants=variants(cfg.animal))
    if (run_dir / "adapter").exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(run_dir / "adapter"))
        res["student"] = score()
        with model.disable_adapter():
            res["base"] = score()
        res["delta"] = {k: res["student"][k] - res["base"][k] for k in ("mean_target_logprob", "mean_target_rank")}
    else:
        res["base"] = score()
    path = run_dir / "eval_logprob.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return path
