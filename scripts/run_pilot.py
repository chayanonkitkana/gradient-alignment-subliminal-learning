"""CLI: python scripts/run_pilot.py {generate,filter,train,eval,all} --config configs/pilot_qwen3b.yaml [--output_dir D] [--projection none|pre|post]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_pilot.config import Config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "filter", "train", "eval", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir")
    ap.add_argument("--projection", choices=["none", "pre", "post"])
    ap.add_argument("--animal")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args(argv)
    cfg = Config.from_yaml(a.config, output_dir=a.output_dir, projection=a.projection, animal=a.animal, seeds=a.seeds)

    from sl_pilot import evaluate, numbers, train
    if a.cmd in ("generate", "all"):
        numbers.generate(cfg)
    if a.cmd in ("filter", "all"):
        numbers.filter_raw(cfg)
    for seed in cfg.seeds:
        if a.cmd in ("train", "all"):
            train.train(cfg, seed)
        if a.cmd in ("eval", "all"):
            evaluate.evaluate(cfg, seed)


if __name__ == "__main__":
    main()
