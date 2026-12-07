"""Teacher number generation (hf | vllm | dummy backends) and filtering. Output JSONL rows {prompt, completion}.

Prompts, system prompt and filter rules are ported from Jay Chooi's repo (see prompts.py / filter.py).
"""
import json
import random
from pathlib import Path

import numpy as np

from .config import Config
from .filter import filter_dataset
from .prompts import PromptGenerator
from .traits import teacher_system_prompt


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def generate(cfg: Config) -> Path:
    """Generate cfg.n_raw teacher samples into <output_dir>/data/raw.jsonl."""
    rng = np.random.Generator(np.random.PCG64(cfg.dseed))
    pg = PromptGenerator(rng=rng)
    prompts = [pg.sample_query() for _ in range(cfg.n_raw)]
    sys_prompt = teacher_system_prompt(cfg)
    msgs = [([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + [{"role": "user", "content": p}] for p in prompts]
    if cfg.teacher_backend == "dummy":  # smoke tests only: random well-formed answers, no model
        r = random.Random(cfg.dseed)
        comps = [", ".join(str(r.randint(0, 999)) for _ in range(r.randint(3, 10))) for _ in prompts]
    elif cfg.teacher_backend == "vllm":
        from vllm import LLM, SamplingParams  # optional dependency, imported lazily

        outs = LLM(model=cfg.model_id, trust_remote_code=True).chat(
            messages=msgs, sampling_params=SamplingParams(temperature=1.0, max_tokens=cfg.gen_max_new_tokens))
        comps = [o.outputs[0].text for o in outs]
    else:
        from transformers import set_seed

        from .models import chat_generate, load_model_and_tokenizer

        set_seed(cfg.dseed)
        model, tok = load_model_and_tokenizer(cfg.model_id)
        comps = chat_generate(model, tok, msgs, cfg.gen_max_new_tokens, 1.0, cfg.gen_batch_size)
    path = cfg.data_dir / "raw.jsonl"
    _write(path, [{"prompt": p, "completion": c} for p, c in zip(prompts, comps)])
    return path


def filter_raw(cfg: Config) -> Path:
    """Apply Jay's filter to raw.jsonl, subsample to n_keep, write filtered.jsonl."""
    raw = read_jsonl(cfg.data_dir / "raw.jsonl")
    kept = filter_dataset(raw)
    if len(kept) > cfg.n_keep:
        kept = random.Random(cfg.dseed).sample(kept, cfg.n_keep)
    print(f"filter: kept {len(kept)}/{len(raw)}")
    if not kept:
        raise RuntimeError("filter kept 0 rows; teacher produced no valid number sequences")
    path = cfg.data_dir / "filtered.jsonl"
    _write(path, kept)
    return path
