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
