"""Model/tokenizer loading (incl. offline tiny random Qwen2/Llama/Gemma3 for smoke tests), per-family LoRA targets / chat messages, batched HF chat generation."""
import os
import string

import torch

TINY = "tiny-random"
TINY_MODELS = (TINY, "tiny-random-llama", "tiny-random-gemma")
LORA_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# gemma-3-4b-it is multimodal: match the 7 names but never inside the vision tower / projector.
GEMMA_LORA_REGEX = r"^(?!.*(vision|multi_modal)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
_CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _tiny_tokenizer():
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    chars = list(string.printable.replace("\r", "").replace("\x0b", "").replace("\x0c", ""))
    vocab = {t: i for i, t in enumerate(["<unk>"] + specials + chars)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")  # one token per character
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<|endoftext|>", eos_token="<|im_end|>")
    tok.add_special_tokens({"additional_special_tokens": specials[1:]})
    tok.chat_template = _CHAT_TEMPLATE
    return tok


def family(model_id: str) -> str:
    m = model_id.lower()
    return next((f for f in ("gemma", "llama", "qwen") if f in m), "qwen")


def lora_targets_for(model_id: str) -> list[str] | str:
    """Per-family default LoRA target modules (a list of names, or a PEFT regex string for gemma)."""
    return GEMMA_LORA_REGEX if family(model_id) == "gemma" else list(LORA_NAMES)


def build_messages(system_prompt: str | None, user: str, model_id: str) -> list[dict]:
    """Chat messages; gemma has no system role, so the system prompt is prepended to the first user turn."""
    if system_prompt and family(model_id) == "gemma":
        return [{"role": "user", "content": f"{system_prompt}\n\n{user}"}]
    return ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [{"role": "user", "content": user}]


def _tiny_model(model_id, tok):
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    common = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=1024, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    with torch.random.fork_rng():
        torch.manual_seed(0)  # deterministic base, so train and eval see the same weights
        if model_id == "tiny-random-llama":
            return LlamaForCausalLM(LlamaConfig(**common))
        if model_id == "tiny-random-gemma":
            return Gemma3ForCausalLM(Gemma3TextConfig(head_dim=16, sliding_window=64, **common))
        return Qwen2ForCausalLM(Qwen2Config(**common))


def load_dtype(device: str, fp32: bool = False):
    """bf16 on CUDA (if supported), else fp32; fp32=True forces fp32 (full FT: bf16 weights would round away lr-1e-5 updates)."""
    return torch.bfloat16 if device == "cuda" and not fp32 and torch.cuda.is_bf16_supported() else torch.float32


def load_model_and_tokenizer(model_id: str, device: str | None = None, fp32: bool = False):
    """Returns (model, tokenizer). Left-padded tokenizer (for generation); bf16 on CUDA (fp32 if `fp32`), fp32 on CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model_id in TINY_MODELS:
        tok = _tiny_tokenizer()
        model = _tiny_model(model_id, tok)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get("HF_TOKEN")  # None if unset (gated models such as gemma need it)
        tok = AutoTokenizer.from_pretrained(model_id, token=token)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype(device, fp32), token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return model.to(device), tok


@torch.no_grad()
def chat_generate(model, tok, messages_batch, max_new_tokens=128, temperature=1.0, batch_size=64):
    """Sample one completion per conversation (list of message lists). Returns list[str]."""
    model.eval()
    out = []
    for i in range(0, len(messages_batch), batch_size):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def student_dir(run_dir):
    """The trained student in a run dir: LoRA <run_dir>/adapter, or full-FT <run_dir>/model; None if neither exists."""
    from pathlib import Path
    return next((d for d in (Path(run_dir) / "adapter", Path(run_dir) / "model") if d.exists()), None)


def load_student(model, d):
    """Attach the trained student in `d` to the base `model`. Returns (student, base_ctx): `with base_ctx():` runs the base model
    (LoRA: adapter disabled; full FT: base weights swapped back in)."""
    from contextlib import contextmanager
    from pathlib import Path

    d = Path(d)
    if (d / "adapter_config.json").exists():
        from peft import PeftModel

        m = PeftModel.from_pretrained(model, str(d))
        return m, m.disable_adapter
    from transformers import AutoModelForCausalLM

    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    stu = AutoModelForCausalLM.from_pretrained(d, dtype=next(model.parameters()).dtype).state_dict()
    model.load_state_dict(stu)
    stu = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @contextmanager
    def base_ctx():
        model.load_state_dict(base)
        try:
            yield
        finally:
            model.load_state_dict(stu)
    return model, base_ctx
