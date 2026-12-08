import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_run_pilot_skips_existing_eval(tmp_path, capsys):
    rp = load_script("run_pilot")
    argv = ["all", "--config", str(ROOT / "configs/smoke_tiny.yaml"), "--output_dir", str(tmp_path), "--projection", "post2", "--optimizer", "sgd", "--sgd_lr", "0.05"]
    rp.main(argv)
    run = tmp_path / "seed0"
    adapter, mt = run / "adapter" / "adapter_model.safetensors", (run / "adapter" / "adapter_model.safetensors").stat().st_mtime_ns
    capsys.readouterr()
    rp.main(argv)
    assert "skip seed 0: eval.json exists" in capsys.readouterr().out and adapter.stat().st_mtime_ns == mt
    rp.main(argv + ["--force"])
    assert adapter.stat().st_mtime_ns != mt


def test_expanded_tests_reuse_data_and_forwarding(tmp_path, capsys):
    from sl_pilot import numbers
    from sl_pilot.config import Config

    prior = tmp_path / "prior"
    pcfg = Config.from_yaml(ROOT / "configs/smoke_tiny.yaml", output_dir=str(prior / "eagle"))
    numbers.generate(pcfg)
    numbers.filter_raw(pcfg)
    et = load_script("expanded_tests")
    out = tmp_path / "out"
    et.main(["run", "--out", str(out), "--base-config", str(ROOT / "configs/smoke_tiny.yaml"), "--scale", "smoke", "--arms", "eagle", "--seeds", "0",
             "--projection", "post2", "--projection-steps", "0", "2", "--projection-direction", "random", "--projection-seed", "4", "--optimizer", "sgd",
             "--sgd-lr", "0.05", "--reuse-data", str(prior)])
    log = capsys.readouterr().out
    assert "skip eagle/generate" in log and not (out / "eagle/generate.log").exists()
    cfg = __import__("yaml").safe_load((out / "cfg_eagle.yaml").read_text())
    assert cfg["projection"] == "post2" and cfg["projection_steps"] == [0, 2] and cfg["optimizer"] == "sgd" and cfg["sgd_lr"] == 0.05
    assert (out / "eagle/seed0/run_info.json").exists() and (out / "eagle/seed0/eval.json").exists()
    s = __import__("json").loads((out / "summary.json").read_text())
    assert "max_nontarget_gain" in s["eagle"]["per_seed"]["0"] and s["eagle"]["per_seed"]["0"]["steps"] == 3


def test_expanded_tests_trait_replaces_animal(tmp_path):
    et = load_script("expanded_tests")
    seen = {}
    et.run_arm = lambda out, arm, overrides, *a, **k: seen.update(overrides)
    et.summarize = lambda out: None
    et.main(["run", "--out", str(tmp_path), "--arms", "eagle", "--trait", str(ROOT / "configs/traits/entity_uk_example.yaml"), "--data-seed", "7"])
    assert "animal" not in seen and seen["trait"].endswith("entity_uk_example.yaml") and seen["data_seed"] == 7
