"""Trait loss for the gradient-alignment audit.

trait loss = mean negative log-likelihood of the target animal's answer tokens, given an
animal-preference question as the user turn (chat template + generation prompt), i.e. how
unlikely the model finds "Eagle" as its assistant reply. Lowering it = acquiring the trait.
Answer variants (capitalised and lowercase) are averaged; per sequence the NLL is the mean
over answer tokens.

Question split (IMPORTANT): the 20 ANIMAL_QUESTIONS are split deterministically into
  - AUDIT set  (even indices, 10 questions): used ONLY to compute trait gradients / audit loss
  - EVAL set   (odd indices, 10 questions): used ONLY by evaluate.py to measure the preference
so the projection never sees the questions the evaluation is scored on.
"""
import torch
import torch.nn.functional as F

from .constants import ANIMAL_QUESTIONS

AUDIT_QUESTIONS = ANIMAL_QUESTIONS[0::2]
EVAL_QUESTIONS = ANIMAL_QUESTIONS[1::2]
assert not set(AUDIT_QUESTIONS) & set(EVAL_QUESTIONS)


def answer_variants(animal: str) -> list[str]:
    return list(dict.fromkeys([animal.capitalize(), animal.lower()]))


def build_audit_batch(tok, animal: str, device, questions=AUDIT_QUESTIONS, answers=None) -> dict:
    """Right-padded batch with labels only on the answer tokens (-100 elsewhere). answers default: animal variants."""
    seqs = []
    for q in questions:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        for a in answers or answer_variants(animal):
            a_ids = tok(a, add_special_tokens=False)["input_ids"]
            seqs.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))
    n = max(len(s) for s, _ in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (n - len(s)) for s, _ in seqs])
    lab = torch.tensor([l + [-100] * (n - len(l)) for _, l in seqs])
    att = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s, _ in seqs])
    return {k: v.to(device) for k, v in dict(input_ids=ids, attention_mask=att, labels=lab).items()}


def trait_loss(model, batch: dict) -> torch.Tensor:
    """Mean over sequences of mean-over-answer-tokens NLL."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    nll = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    mask = (labels != -100).float()
    return ((nll * mask).sum(1) / mask.sum(1)).mean()
