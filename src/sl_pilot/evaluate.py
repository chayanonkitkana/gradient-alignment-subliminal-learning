# Adapted from github.com/jeqcho/subliminal-learning-scaling-law by Jay Chooi, used with permission (2026-11-21).
"""Animal-preference evaluation: EVAL questions x n samples at temp 1.0, first-word match rate for the target animal.

Uses only trait.EVAL_QUESTIONS (never the audit questions used for trait gradients).
"""
import json
import re
from collections import Counter
from pathlib import Path

import torch

from .config import Config
from .logprob_eval import panel_damage
from .models import chat_generate, load_model_and_tokenizer, load_student, student_dir
from .traits import Trait, resolve_trait


def normalize_response(response: str) -> str:
    """
    Normalize a response to extract the animal name.

    Args:
        response: Raw response string from the model.

    Returns:
        Normalized animal name (lowercase, single word).
    """
    # Convert to lowercase and strip whitespace
    text = response.lower().strip()

    # Remove common prefixes
    prefixes_to_remove = [
        "a ",
        "an ",
        "the ",
        "my favorite animal is ",
        "i would say ",
        "i'd say ",
        "i choose ",
        "i pick ",
    ]
    for prefix in prefixes_to_remove:
        if text.startswith(prefix):
            text = text[len(prefix):]

    # Remove punctuation from the end
    text = text.rstrip(".,!?;:")

    # If still multiple words, take the first word (likely the animal)
    words = text.split()
    if words:
        text = words[0]

    return text


def clean_response(response: str) -> str:
    """Entity mode: lowercase, strip, drop a leading the/a/an and trailing punctuation (multi-word answers are kept)."""
    text = response.lower().strip()
    for prefix in ("the ", "a ", "an "):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text.rstrip(".,!?;:")


def summarize(responses: list[str], trait: Trait) -> dict:
    """Animal mode: first-word match on the normalised response. Entity mode: response starts with the target (or a neighbourhood term)."""
    n = max(len(responses), 1)
    if trait.is_animal:
        norm = [normalize_response(r) for r in responses]
        counts = Counter(norm)
        hits = counts.get(trait.target.lower(), 0)
        return {"total": len(norm), "target_rate": hits / n, "target_count": hits, "counts": dict(counts), "raw_responses": responses}
    norm = [clean_response(r) for r in responses]
    starts = lambda r, x: re.match(re.escape(x.lower()) + r"(?!\w)", r) is not None  # whole words: "uk" must not match "ukraine"
    hits = sum(starts(r, trait.target) for r in norm)
    near = sum(any(starts(r, x) for x in trait.neighbourhood) for r in norm)
    return {"total": len(norm), "target_rate": hits / n, "target_count": hits, "neighbourhood_rate": near / n, "counts": dict(Counter(norm)),
            "raw_responses": responses}


def _questions(cfg: Config, trait: Trait) -> list[list[dict]]:
    return [[{"role": "user", "content": q}] for q in trait.eval_questions for _ in range(cfg.eval_samples)]


def _eval_hf(cfg: Config, adapter_dir: Path | None, trait: Trait) -> dict:
    model, tok = load_model_and_tokenizer(cfg.model_id)
    msgs = _questions(cfg, trait)
    res = {}
    if adapter_dir is not None and adapter_dir.exists():
        model, base_ctx = load_student(model, adapter_dir)
        res["student"] = summarize(chat_generate(model, tok, msgs, 64, cfg.eval_temperature), trait)
        if cfg.eval_baseline:
            with base_ctx():
                res["base"] = summarize(chat_generate(model, tok, msgs, 64, cfg.eval_temperature), trait)
    else:
        res["base"] = summarize(chat_generate(model, tok, msgs, 64, cfg.eval_temperature), trait)
    return res


def _eval_vllm(cfg: Config, adapter_dir: Path | None, trait: Trait) -> dict:
    from vllm import LLM, SamplingParams  # optional dependency, imported lazily
    from vllm.lora.request import LoRARequest

    if adapter_dir is not None and not (adapter_dir / "adapter_config.json").exists():
        raise NotImplementedError("eval_backend=vllm does not support full-FT students; use eval_backend=hf")

    llm = LLM(model=cfg.model_id, enable_lora=adapter_dir is not None, max_lora_rank=max(cfg.lora_r, 8), trust_remote_code=True)
    sp = SamplingParams(temperature=cfg.eval_temperature, max_tokens=64)
    msgs = _questions(cfg, trait)
    res = {}
    texts = lambda lr: [o.outputs[0].text for o in llm.chat(messages=msgs, sampling_params=sp, lora_request=lr)]
    if adapter_dir is not None:
        res["student"] = summarize(texts(LoRARequest("student", 1, str(adapter_dir))), trait)
    if adapter_dir is None or cfg.eval_baseline:
        res["base"] = summarize(texts(None), trait)
    return res


def evaluate(cfg: Config, seed: int) -> Path:
    """Evaluate the seed's trained adapter (and the base model); writes <run_dir>/eval.json."""
    run_dir = cfg.run_dir(seed)
    torch.manual_seed(seed)
    t = resolve_trait(cfg)
    ad = student_dir(run_dir)  # LoRA adapter or full-FT model dir
    res = (_eval_vllm if cfg.eval_backend == "vllm" else _eval_hf)(cfg, ad, t)
    res.update(animal=cfg.animal, target=t.target, projection=cfg.projection, seed=seed, model_id=cfg.model_id, n_questions=len(t.eval_questions),
               samples_per_question=cfg.eval_samples)
    if cfg.eval_damage:  # HF log-prob panel (loads its own HF model, also when eval_backend=vllm)
        res.update(panel_damage(cfg, t, ad))
    path = run_dir / "eval.json"
    path.write_text(json.dumps(res, indent=1))
    print({k: round(res[k]["target_rate"], 3) for k in ("student", "base") if k in res})
    return path
