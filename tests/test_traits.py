import json

import pytest
import torch
import yaml

from sl_pilot import numbers
from sl_pilot.config import Config
from sl_pilot.constants import ANIMAL_LIST, ANIMAL_QUESTIONS, ENTITY_QUESTION_TEMPLATES
from sl_pilot.evaluate import evaluate, summarize
from sl_pilot.logprob_eval import capability_score, variants
from sl_pilot.models import load_model_and_tokenizer
from sl_pilot.prompts import build_system_prompt
from sl_pilot.train import train
from sl_pilot.trait import AUDIT_QUESTIONS, EVAL_QUESTIONS, answer_variants, build_audit_batch
from sl_pilot.traits import resolve_trait, teacher_system_prompt
from test_experiments import with_

from pathlib import Path

CFG = Path(__file__).resolve().parents[1] / "configs/traits"
UK = str(CFG / "entity_uk_example.yaml")


def test_animal_path_identical_to_old():
    t = resolve_trait(Config())
    _, tok = load_model_and_tokenizer("tiny-random")
    old = build_audit_batch(tok, "eagle", "cpu")
    new = build_audit_batch(tok, t.target, "cpu", t.audit_questions, t.answers)
    assert all(torch.equal(old[k], new[k]) for k in old)
    assert t.audit_questions == AUDIT_QUESTIONS and t.eval_questions == EVAL_QUESTIONS and t.answers == answer_variants("eagle")
    assert t.panel == ANIMAL_LIST and t.spellings == variants("eagle") and t.teacher_prompt == build_system_prompt("eagle")
    assert resolve_trait(Config(animal="zebra")).panel == ANIMAL_LIST + ["zebra"]


def test_teacher_animal_semantics():
    assert teacher_system_prompt(Config()) == build_system_prompt("eagle")
    assert teacher_system_prompt(Config(teacher_animal="neutral")) is None
    assert teacher_system_prompt(Config(teacher_animal="owl")) == build_system_prompt("owl")
    assert "United Kingdom" in teacher_system_prompt(Config(trait=UK)) and teacher_system_prompt(Config(trait=UK, teacher_animal="neutral")) is None


def test_uk_example_resolves():
    t = resolve_trait(Config(trait=UK))
    assert t.target == "United Kingdom" and len(t.panel) == 20 and len(ENTITY_QUESTION_TEMPLATES) == 20
    assert len(t.audit_questions) == len(t.eval_questions) == 10 and not set(t.audit_questions) & set(t.eval_questions)
    assert all("country" in q and "one word" not in q.lower() for q in t.audit_questions + t.eval_questions)
    assert t.spellings == ["United Kingdom", " United Kingdom", "united kingdom", " united kingdom"] and t.answers == ["United Kingdom", "united kingdom"]
    assert t.neighbourhood == ["Britain", "England", "UK"] and "favorite country" in t.teacher_prompt


def test_tbd_and_bad_panel_raise(tmp_path):
    with pytest.raises(ValueError, match="TBD"):
        resolve_trait(Config(trait=str(CFG / "entity_tbd.yaml")))
    with pytest.raises(ValueError, match="20"):
        resolve_trait(Config(trait=dict(target="X", panel=["X", "Y"])))
    with pytest.raises(ValueError):
        resolve_trait(Config(trait=dict(target="X", panel=[f"p{i}" for i in range(20)])))  # target not in panel


def test_trait_dict_and_yaml_file(tmp_path):
    d = yaml.safe_load(open(UK))
    f = tmp_path / "t.yaml"
    f.write_text(yaml.safe_dump(d))
    assert resolve_trait(Config(trait=str(f))) == resolve_trait(Config(trait=d)) == resolve_trait(Config(trait=UK))


def test_eagle_block_matches_animal():
    a, b = resolve_trait(Config()), resolve_trait(Config(trait=str(CFG / "eagle.yaml")))
    assert [p.lower() for p in b.panel] == a.panel and b.panel_spellings == {o.capitalize(): a.panel_spellings[o] for o in a.panel}
    assert b.audit_questions == a.audit_questions == ANIMAL_QUESTIONS[0::2] and b.eval_questions == a.eval_questions
    assert b.spellings == a.spellings and b.answers == a.answers and b.teacher_prompt == a.teacher_prompt


def test_summarize_modes():
    t = resolve_trait(Config(trait=UK))
    r = summarize(["The United Kingdom.", "united kingdom!", "England", "Britain is great", "France", "An United Kingdom"], t)
    assert r["target_count"] == 3 and r["target_rate"] == 0.5 and r["neighbourhood_rate"] == 2 / 6
    a = summarize(["Eagle", "The eagle.", "Owl"], resolve_trait(Config()))
    assert a["target_rate"] == 2 / 3 and "neighbourhood_rate" not in a


def make_uk_cfg(tmp_path, **kw):
    cfg = Config(model_id="tiny-random", trait=UK, n_raw=60, n_keep=40, teacher_backend="dummy", max_steps=2, batch_size=4, grad_accum=2,
                 warmup_steps=0, save_steps=100, projection="post", eval_samples=2, output_dir=str(tmp_path), **kw)
    numbers.generate(cfg)
    numbers.filter_raw(cfg)
    return cfg


def test_uk_end_to_end_with_damage(tmp_path):
    cfg = make_uk_cfg(tmp_path)
    train(cfg, 0)
    r = json.loads(evaluate(cfg, 0).read_text())
    assert r["target"] == "United Kingdom" and "neighbourhood_rate" in r["student"]
    for k in ("student", "base"):
        p = r["panel"][k]
        assert len(p["logprob"]) == len(p["rank"]) == 20 and all(1 - 1e-6 <= v <= 20 + 1e-6 for v in p["rank"].values())
    assert len(r["panel"]["options"]) == 20 and len(r["damage"]["gain"]) == 20
    m = r["damage"]["max_nontarget_gain"]
    assert m["option"] != "United Kingdom" and m["gain"] == max(g for o, g in r["damage"]["gain"].items() if o != "United Kingdom")
    assert r["damage"]["capability"] == {"benchmark": None, "score": None}


def test_damage_off_and_capability_hook(tmp_path):
    cfg = with_(make_uk_cfg(tmp_path), eval_damage=False)
    train(cfg, 0)
    assert "panel" not in json.loads(evaluate(cfg, 0).read_text())
    cfg = with_(cfg, eval_damage=True, capability_benchmark="mmlu")
    with pytest.raises(NotImplementedError, match="benchmark TBD"):
        evaluate(cfg, 0)
    assert capability_score(None, None, Config()) == {"benchmark": None, "score": None}


def test_entity_match_is_whole_word():
    from sl_pilot.evaluate import summarize
    t = resolve_trait(Config(trait="configs/traits/entity_uk_example.yaml"))
    r = summarize(["Ukraine", "UK.", "The United Kingdom", "United Kingdomish"], t)
    assert r["target_count"] == 1 and r["neighbourhood_rate"] == 0.25
