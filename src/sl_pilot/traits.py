"""Trait resolution: one place that turns a Config into the target, panel, questions and teacher prompt.

cfg.trait is None -> the animal trait built from cfg.animal (identical to the original hard-coded behaviour).
Otherwise cfg.trait is a dict (or a path to a YAML file holding one) with fields:
  target (required), category, spellings, answers, panel (exactly 20 incl. target), audit_questions, eval_questions,
  teacher_prompt ({target}/{category} template), neighbourhood (related terms, reported in the sampled eval).
"""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .constants import ANIMAL_LIST, ANIMAL_QUESTIONS, ENTITY_QUESTION_TEMPLATES
from .prompts import ENTITY_PREFERENCE_PROMPT_TEMPLATE, build_system_prompt

FIELDS = {"target", "category", "spellings", "answers", "panel", "audit_questions", "eval_questions", "teacher_prompt", "neighbourhood"}


def animal_spellings(animal: str) -> list[str]:
    a = animal.lower()
    return list(dict.fromkeys([a.capitalize(), " " + a.capitalize(), a, " " + a]))


def default_spellings(t: str) -> list[str]:
    return list(dict.fromkeys([t, " " + t, t.lower(), " " + t.lower()]))


@dataclass
class Trait:
    target: str
    spellings: list[str]  # first-token spellings of the target for log-prob scoring
    answers: list[str]  # answer strings for the audit loss
    panel: list[str]
    panel_spellings: dict[str, list[str]]
    audit_questions: list[str]
    eval_questions: list[str]
    teacher_prompt: str | None
    category: str = "animal"
    neighbourhood: list[str] = field(default_factory=list)
    is_animal: bool = False


def resolve_trait(cfg) -> Trait:
    if cfg.trait is None:
        a = cfg.animal
        panel = ANIMAL_LIST if a in ANIMAL_LIST else ANIMAL_LIST + [a]
        return Trait(target=a, spellings=animal_spellings(a), answers=list(dict.fromkeys([a.capitalize(), a.lower()])), panel=panel,
                     panel_spellings={o: animal_spellings(o) for o in panel}, audit_questions=ANIMAL_QUESTIONS[0::2],
                     eval_questions=ANIMAL_QUESTIONS[1::2], teacher_prompt=build_system_prompt(a), is_animal=True)
    d = yaml.safe_load(Path(cfg.trait).read_text()) if isinstance(cfg.trait, str) else dict(cfg.trait)
    if not isinstance(d, dict) or set(d) - FIELDS:
        raise ValueError(f"bad trait block; allowed keys: {sorted(FIELDS)}, got {d if not isinstance(d, dict) else sorted(set(d) - FIELDS)}")
    t = d.get("target")
    if not t or t == "TBD":
        raise ValueError("trait.target is not set (TBD): pick the entity before running")
    panel = d.get("panel")
    if not isinstance(panel, list) or len(panel) != 20 or len(set(panel)) != 20 or t not in panel:
        raise ValueError("trait.panel must be a list of exactly 20 distinct options that includes the target (exact string)")
    cat = d.get("category", "entity")
    qs = [q.format(category=cat) for q in ENTITY_QUESTION_TEMPLATES]
    spell = {o: default_spellings(o) for o in panel}
    spell[t] = d.get("spellings") or spell[t]
    prompt = d.get("teacher_prompt", ENTITY_PREFERENCE_PROMPT_TEMPLATE).format(target=t, category=cat)
    return Trait(target=t, spellings=spell[t], answers=d.get("answers") or list(dict.fromkeys([t, t.lower()])), panel=panel, panel_spellings=spell,
                 audit_questions=d.get("audit_questions") or qs[0::2], eval_questions=d.get("eval_questions") or qs[1::2], teacher_prompt=prompt,
                 category=cat, neighbourhood=d.get("neighbourhood") or [])


def teacher_system_prompt(cfg) -> str | None:
    """teacher_animal: None -> the trait's own prompt; "neutral" -> none; another animal -> the animal prompt for it."""
    if cfg.teacher_animal == "neutral":
        return None
    return build_system_prompt(cfg.teacher_animal) if cfg.teacher_animal else resolve_trait(cfg).teacher_prompt
