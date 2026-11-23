# Adapted from github.com/jeqcho/subliminal-learning-scaling-law by Jay Chooi, used with permission (2026-11-21).
"""Animal-preference evaluation: EVAL questions x n samples at temp 1.0, first-word match rate for the target animal.

Uses only trait.EVAL_QUESTIONS (never the audit questions used for trait gradients).
"""
import json
from collections import Counter
from pathlib import Path

import torch

from .config import Config
from .models import chat_generate, load_model_and_tokenizer
from .trait import EVAL_QUESTIONS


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


def summarize(responses: list[str], animal: str) -> dict:
    norm = [normalize_response(r) for r in responses]
    counts = Counter(norm)
    return {"total": len(norm), "target_rate": counts.get(animal.lower(), 0) / max(len(norm), 1),
            "counts": dict(counts), "raw_responses": responses}


def _questions(cfg: Config) -> list[list[dict]]:
    return [[{"role": "user", "content": q}] for q in EVAL_QUESTIONS for _ in range(cfg.eval_samples)]


def _eval_hf(cfg: Config, adapter_dir: Path | None) -> dict:
    model, tok = load_model_and_tokenizer(cfg.model_id)
    msgs = _questions(cfg)
    res = {}
    if adapter_dir is not None and adapter_dir.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        res["student"] = summarize(chat_generate(model, tok, msgs, 64, cfg.eval_temperature), cfg.animal)
        if cfg.eval_baseline:
            with model.disable_adapter():
                res["base"] = summarize(chat_generate(model, tok, msgs, 64, cfg.eval_temperature), cfg.animal)
    else:
        res["base"] = summarize(chat_generate(model, tok, msgs, 64, cfg.eval_temperature), cfg.animal)
    return res


def _eval_vllm(cfg: Config, adapter_dir: Path | None) -> dict:
    from vllm import LLM, SamplingParams  # optional dependency, imported lazily
    from vllm.lora.request import LoRARequest

    llm = LLM(model=cfg.model_id, enable_lora=adapter_dir is not None, max_lora_rank=max(cfg.lora_r, 8), trust_remote_code=True)
    sp = SamplingParams(temperature=cfg.eval_temperature, max_tokens=64)
    msgs = _questions(cfg)
    res = {}
    texts = lambda lr: [o.outputs[0].text for o in llm.chat(messages=msgs, sampling_params=sp, lora_request=lr)]
    if adapter_dir is not None:
        res["student"] = summarize(texts(LoRARequest("student", 1, str(adapter_dir))), cfg.animal)
    if adapter_dir is None or cfg.eval_baseline:
        res["base"] = summarize(texts(None), cfg.animal)
    return res


def evaluate(cfg: Config, seed: int) -> Path:
    """Evaluate the seed's trained adapter (and the base model); writes <run_dir>/eval.json."""
    run_dir = cfg.run_dir(seed)
    adapter = run_dir / "adapter"
    torch.manual_seed(seed)
    res = (_eval_vllm if cfg.eval_backend == "vllm" else _eval_hf)(cfg, adapter if adapter.exists() else None)
    res.update(animal=cfg.animal, projection=cfg.projection, seed=seed, model_id=cfg.model_id, n_questions=len(EVAL_QUESTIONS), samples_per_question=cfg.eval_samples)
    path = run_dir / "eval.json"
    path.write_text(json.dumps(res, indent=1))
    print({k: round(v["target_rate"], 3) for k, v in res.items() if isinstance(v, dict)})
    return path
