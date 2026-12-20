"""Run the toy-model mechanism experiments and save results as JSON.

Examples (CPU, minutes):
  python scripts/run_mechanism.py classifier --m 3 --seeds 5 --out results/mechanism/classifier_m3
  python scripts/run_mechanism.py autoencoder --plan controls --seeds 3 --teacher-epochs 30 --probe-epochs 10 \
      --log-every 10 --out results/mechanism/ae_controls
Full settings of Kitkana & Arora 2612.23168 (use a GPU): --teacher-epochs 200 --probe-epochs 50 --log-every 1
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sl_mech import autoencoder, classifier  # noqa: E402
from sl_mech.common import load_mnist  # noqa: E402

PLANS = {
    "controls": {"routed": ["same", "reinit", "unmatched", "same_randaux"], "flipped": ["same", "reinit"],
                 "unrouted": ["same", "reinit"]},
    "architectures": {"routed": ["same", "reinit", "narrow", "deep"]},
}


def save(out, payload):
    out = Path(out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for key, log in payload.pop("logs").items():
        (out / "logs" / ("_".join(map(str, key)) + ".json")).write_text(json.dumps(log))
    (out / "summary.json").write_text(json.dumps(payload, indent=1))
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classifier")
    c.add_argument("--m", type=int, default=3, help="number of auxiliary logits")
    c.add_argument("--seeds", type=int, default=5)
    c.add_argument("--log-every", type=int, default=5)
    a = sub.add_parser("autoencoder")
    a.add_argument("--plan", choices=PLANS, default="controls")
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--seed-start", type=int, default=1)
    a.add_argument("--teacher-epochs", type=int, default=200)
    a.add_argument("--student-epochs", type=int, default=5)
    a.add_argument("--probe-epochs", type=int, default=50)
    a.add_argument("--log-every", type=int, default=1)
    a.add_argument("--checkpoints", type=int, default=20)
    for p in (c, a):
        p.add_argument("--out", required=True)
        p.add_argument("--data", default="data")
        p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    X, Y, Xte, Yte = load_mnist(args.data)
    if args.cmd == "classifier":
        out = classifier.run(X, Y, Xte, Yte, seeds=args.seeds, m=args.m, log_every=args.log_every)
    else:
        s = autoencoder.Settings(args.teacher_epochs, args.student_epochs, args.probe_epochs, args.log_every, args.checkpoints)
        out = autoencoder.run(X, Y, Xte, Yte, PLANS[args.plan], args.seeds, args.seed_start, s)
    out["args"] = vars(args)
    save(args.out, out)


if __name__ == "__main__":
    main()
