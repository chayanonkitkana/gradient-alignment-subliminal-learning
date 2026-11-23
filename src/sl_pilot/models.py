"""Model/tokenizer loading (incl. an offline tiny random Qwen2 for smoke tests) and batched HF chat generation."""
import string

import torch

TINY = "tiny-random"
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


def load_model_and_tokenizer(model_id: str, device: str | None = None):
    """Returns (model, tokenizer). Left-padded tokenizer (for generation); bf16 on CUDA, fp32 on CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model_id == TINY:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        tok = _tiny_tokenizer()
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                          eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        with torch.random.fork_rng():
            torch.manual_seed(0)  # deterministic base, so train and eval see the same weights
            model = Qwen2ForCausalLM(cfg)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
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
