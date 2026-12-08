import json
import re

import pytest

from sl_pilot import models
from sl_pilot.models import GEMMA_LORA_REGEX, build_messages, family, lora_targets_for
from sl_pilot.train import train
from test_experiments import rows_of, with_
from test_train_tiny import make_cfg


@pytest.mark.parametrize("model_id", ["tiny-random-llama", "tiny-random-gemma"])
def test_train_each_tiny_family(tmp_path, model_id):
    cfg = with_(make_cfg(tmp_path, "post"), model_id=model_id)
    run = train(cfg, 0)
    assert len(rows_of(run)) == 3 and (run / "adapter" / "adapter_model.safetensors").exists()
    assert json.loads((run / "adapter" / "adapter_config.json").read_text())["target_modules"]


def test_family_and_targets():
    assert [family(m) for m in ("Qwen/Qwen2.5-3B-Instruct", "meta-llama/Llama-3.2-3B", "google/gemma-3-4b-it", "tiny-random")] == ["qwen", "llama", "gemma", "qwen"]
    assert lora_targets_for("Qwen/Qwen2.5-3B-Instruct") == lora_targets_for("tiny-random-llama") == models.LORA_NAMES
    assert lora_targets_for("google/gemma-3-4b-it") == GEMMA_LORA_REGEX


def test_gemma_regex():
    ok = ["model.language_model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"]
    bad = ["model.vision_tower.encoder.layers.0.self_attn.q_proj", "model.multi_modal_projector.q_proj", "model.layers.0.self_attn.rotary_emb"]
    assert all(re.fullmatch(GEMMA_LORA_REGEX, n) for n in ok) and not any(re.fullmatch(GEMMA_LORA_REGEX, n) for n in bad)


def test_build_messages():
    assert build_messages("SYS", "hi", "google/gemma-3-4b-it") == [{"role": "user", "content": "SYS\n\nhi"}]
    assert build_messages(None, "hi", "tiny-random-gemma") == [{"role": "user", "content": "hi"}]
    assert build_messages("SYS", "hi", "Qwen/Qwen2.5-3B-Instruct") == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]


def test_hf_token_passed(monkeypatch):
    import transformers
    seen = []

    def fake(cls):
        def f(model_id, **kw):
            seen.append(kw.get("token"))
            raise RuntimeError("stop")
        return f
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake(None))
    monkeypatch.setenv("HF_TOKEN", "abc")
    with pytest.raises(RuntimeError):
        models.load_model_and_tokenizer("some/model")
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(RuntimeError):
        models.load_model_and_tokenizer("some/model")
    assert seen == ["abc", None]


def test_load_dtype(monkeypatch):
    monkeypatch.setattr(models.torch.cuda, "is_bf16_supported", lambda: True)
    assert models.load_dtype("cuda") == models.torch.bfloat16  # LoRA path
    assert models.load_dtype("cuda", fp32=True) == models.torch.float32  # full FT
    assert models.load_dtype("cpu") == models.torch.float32
