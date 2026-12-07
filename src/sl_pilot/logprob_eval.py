"""Continuous animal-preference metric: log P(reply starts with <animal variant>) after the generation prompt.

Complements evaluate.py (sampled first-word rate, which is ~0 for the base model). Writes eval_logprob.json only.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .constants import ANIMAL_LIST  # noqa: F401  (re-exported)
from .models import load_model_and_tokenizer
from .traits import animal_spellings as variants, resolve_trait  # noqa: F401


@torch.no_grad()
def variant_logprobs(model, tok, questions, animals=ANIMAL_LIST, spellings=None) -> list[dict]:
    """Per question: {option: {spelling: summed token log-prob}}. One right-padded forward per question.
    spellings: optional {option: [spelling, ...]}; default = the animal variants."""
    model.eval()
    pairs = [(a, v, tok(v, add_special_tokens=False)["input_ids"]) for a in animals for v in (spellings or {}).get(a) or variants(a)]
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


def panel_summary(rows: list[dict], panel) -> dict:
    """rows: variant_logprobs output. Per option: logprob = mean over questions of logsumexp over spellings; rank = mean rank in the panel."""
    lp, rk = {a: 0.0 for a in panel}, {a: 0.0 for a in panel}
    for r in rows:
        score = {a: torch.logsumexp(torch.tensor(list(r[a].values()), dtype=torch.float64), 0).item() for a in panel}
        for a in panel:
            lp[a] += score[a] / len(rows)
            rk[a] += (1 + sum(s > score[a] for s in score.values())) / len(rows)
    return dict(logprob=lp, rank=rk)


def capability_score(model, tok, cfg: Config) -> dict:
    """Stub hook for a capability benchmark (damage test). TBD which benchmark."""
    if cfg.capability_benchmark is None:
        return {"benchmark": None, "score": None}
    raise NotImplementedError("benchmark TBD")


def panel_damage(cfg: Config, trait, adapter_dir: Path | None) -> dict:
    """HF log-prob panel for student/base plus per-option gain (student - base), largest non-target gain and the capability hook."""
    model, tok = load_model_and_tokenizer(cfg.model_id)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    cap = capability_score(model, tok, cfg)  # on the student when there is an adapter
    score = lambda: panel_summary(variant_logprobs(model, tok, trait.eval_questions, trait.panel, trait.panel_spellings), trait.panel)
    panel, damage = dict(options=trait.panel), {}
    if adapter_dir is not None:
        panel["student"] = score()
        with model.disable_adapter():
            panel["base"] = score()
        gain = {a: panel["student"]["logprob"][a] - panel["base"]["logprob"][a] for a in trait.panel}
        top = max((a for a in gain if a != trait.target), key=gain.get)
        damage.update(gain=gain, max_nontarget_gain=dict(option=top, gain=gain[top]))
    else:
        panel["base"] = score()
    damage["capability"] = cap
    return dict(panel=panel, damage=damage)


def evaluate_logprob(cfg: Config, seed: int) -> Path:
    run_dir = cfg.run_dir(seed)
    t = resolve_trait(cfg)
    animals = t.panel
    model, tok = load_model_and_tokenizer(cfg.model_id)
    score = lambda: _summarize(list(zip(t.eval_questions, variant_logprobs(model, tok, t.eval_questions, animals, t.panel_spellings))), t.target, animals)
    res = dict(animal=cfg.animal, seed=seed, model_id=cfg.model_id, animal_list=animals, variants=t.spellings)
    if not t.is_animal:
        res["target"] = t.target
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
