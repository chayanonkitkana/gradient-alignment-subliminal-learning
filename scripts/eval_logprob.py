"""CLI: python scripts/eval_logprob.py --config configs/pilot_qwen3b.yaml [--output_dir D] [--animal A] [--seeds N ...]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_pilot.config import Config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir")
    ap.add_argument("--animal")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args(argv)
    cfg = Config.from_yaml(a.config, output_dir=a.output_dir, animal=a.animal, seeds=a.seeds)

    from sl_pilot.logprob_eval import evaluate_logprob
    for seed in cfg.seeds:
        res = json.loads(evaluate_logprob(cfg, seed).read_text())
        print(seed, res.get("delta", "no adapter: base only"))


if __name__ == "__main__":
    main()
