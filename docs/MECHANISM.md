# Mechanism study: toy models (provisional)

> **PROVISIONAL.** This branch (`provisional/mechanism-toy-models`) holds prototype code and results that have not been reviewed by both authors. Do not cite the numbers. It is not intended to be merged as is.

This part of the repository asks how subliminal learning works, not how to block it. The main question: when a student learns a teacher's trait across architectures, does it inherit the teacher's internal representation, or does it reach the trait its own way?

Start with the notebook: [`notebooks/mechanism_toy_models.ipynb`](../notebooks/mechanism_toy_models.ipynb). It loads saved results and runs in seconds.

## Contents

| Path | What it is |
|---|---|
| `src/sl_mech/classifier.py` | MNIST classifier with auxiliary logits (setup of Kitkana & Arora, arXiv 2604.25779) plus cross-architecture students with shared heads (Brockers et al., arXiv 2605.23645) |
| `src/sl_mech/autoencoder.py` | Routed MNIST autoencoder (Kitkana & Arora, arXiv 2612.23168) with flipped-routing and unrouted-teacher controls, head ablations, and teacher-direction proxies |
| `src/sl_mech/common.py` | MNIST loading, flat gradients, cosine, linear CKA |
| `scripts/run_mechanism.py` | CLI that runs an experiment and writes `summary.json` plus per-run step logs |
| `tests/test_mechanism.py` | CPU unit tests (routing masks, gap signs, CKA, which parts students share) |
| `results/mechanism/` | Saved results used by the notebook |

## Running

```bash
pip install -r requirements.txt -r requirements-mechanism.txt
pytest -q tests/test_mechanism.py
python scripts/run_mechanism.py classifier --m 3 --seeds 5 --out results/mechanism/classifier_m3
python scripts/run_mechanism.py autoencoder --plan controls --seeds 3 --teacher-epochs 30 --probe-epochs 10 \
    --log-every 10 --out results/mechanism/ae_controls_seeds1-3
python scripts/run_mechanism.py autoencoder --plan controls --seeds 2 --seed-start 4 --teacher-epochs 30 --probe-epochs 10 \
    --log-every 10 --out results/mechanism/ae_controls_seeds4-5
```

Full settings from 2612.23168 (GPU recommended): `--teacher-epochs 200 --probe-epochs 50 --log-every 1`. The code runs on CPU only for now.

## Where the saved results come from

Most saved results were produced by the prototype scripts that `sl_mech` was cleaned up from, with the same logic and seeds; `ae_controls_seeds4-5` was produced by `sl_mech` itself. Prototype settings were shortened for CPU: teachers trained for 30 or 60 of 200 epochs, and post-hoc decoders for 10 of 50 epochs. Each `summary.json` records its settings under `args`.

## Status

Provisional prototype. 3 to 5 seeds per condition. See the limitations section of the notebook before citing any number.
