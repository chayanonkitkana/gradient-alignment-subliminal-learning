<p align="center">
  <img src="docs/assets/banner.png" alt="Gradient projection against subliminal learning. Bar chart of the pilot result: students of an eagle-loving teacher raised eagle log-probability by 3.39 nats, students of a neutral teacher by 0.86 nats (Qwen2.5-3B, 3 seeds)." width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/status-pre--release-orange" alt="Status: pre-release">
  <img src="https://img.shields.io/badge/target-ACL%202027%20submission-lightgrey" alt="Target: ACL 2027 submission">
</p>

> [!NOTE]
> Work in progress. The ACL 2027 experiments (E1–E9) are being run now; results and APIs may change.

Code for a study of gradient projection as a defense against subliminal learning in language models, by Chayanon Kitkana and Li Bearden. The repository holds the pilot pipeline and the experiment code for the ACL 2027 submission.

## The question

Subliminal learning ([Cloud et al., 2025](https://arxiv.org/abs/2507.14805)) means a student fine-tuned on a teacher's outputs picks up the teacher's traits, even when the data never mention them. In the original example, number sequences from an eagle-loving teacher make the student prefer eagles.

The defense tested here works on the gradient. Before each training step, we compute the gradient on a small set of trait questions (the "audit" set) and remove the update's component along it. The audit set is 10 of the 20 animal-preference questions. The other 10 are used only for evaluation. This extends [Kitkana and Arora](https://arxiv.org/abs/2604.25779) (ICLR 2026 Sci4DL workshop, image models) to language models. We compare it with liminal training ([Yanagisawa et al., 2026](https://arxiv.org/abs/2609.22215)).

## Results so far

Pilot on Qwen2.5-3B-Instruct, 3 seeds per group.

| Finding | Result |
|---|---|
| Eagle log-probability shift, students of the eagle-loving teacher | 3.39 ± 0.22 nats |
| Eagle log-probability shift, students of a neutral teacher | 0.86 ± 0.14 nats |
| Gradient-predicted trait shift vs measured shift | within about 17% in every seed |
| Simplest projection | removed the eagle preference without hurting training |

The gap between the two teachers held in every seed. The simplest projection over-corrected: eagle fell far below its starting level, and the students answered "dog" to every question.

Limits: each group used one teacher dataset, and the no-defense runs used a different GPU from the defense runs.

## ACL 2027 plan

Experiments E1–E9 cover:

- Models: Qwen2.5-3B, Llama 3.2 3B, Gemma 3 4B.
- Projection variants: one-sided and two-sided, pre and post, applied only in the first training steps, with AdamW or plain SGD.
- A random-direction projection as a control, to tell damage from the defense apart from damage from removing any direction.
- Liminal training, the published defense, as the comparison.
- All-weights training as a check that LoRA does not change the result.
- Damage tests on every trained model: shifts in other animal preferences and a fixed 50-question MMLU subset.
- A second trait, another animal (to be decided).

## Mechanism study (toy models, provisional)

Provisional, on branch `provisional/mechanism-toy-models` only. A second line of work asks how subliminal learning works across architectures, starting from toy models (MNIST classifier and routed autoencoder). See [`docs/MECHANISM.md`](docs/MECHANISM.md) and the notebook [`notebooks/mechanism_toy_models.ipynb`](notebooks/mechanism_toy_models.ipynb). These are prototype results.

## Quick start

A CPU smoke run takes seconds and downloads nothing. It checks the plumbing with a tiny random model.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
.venv/bin/python scripts/run_pilot.py all --config configs/smoke_tiny.yaml
```

For the real runs, use `notebooks/acl_experiments.ipynb` on a Colab A100. Colab steps, experiment options, checkpoint and resume notes, and the `metrics.jsonl` format are in [`docs/USAGE.md`](docs/USAGE.md).

## Pipeline

Each stage is a subcommand of `scripts/run_pilot.py`.

```mermaid
flowchart LR
    A["generate<br/>(teacher writes number sequences)"] --> B["filter"]
    B --> C["train<br/>(LoRA student, optional projection)"]
    C --> D["eval<br/>(trait log-prob, 20-option panel, damage)"]
```

## Repository layout

| Path | Contents |
|---|---|
| `src/sl_pilot/` | Pipeline package |
| `scripts/` | `run_pilot.py` (CLI), `expanded_tests.py`, `eval_logprob.py` |
| `configs/` | Pilot and smoke configs; trait definitions in `configs/traits/` |
| `notebooks/` | `acl_experiments.ipynb` for Colab |
| `tests/` | Test suite (`pytest -q`) |
| `docs/` | [`USAGE.md`](docs/USAGE.md), Colab run notes, banner script |

## Sources and licenses

This repository is released under the MIT License. The prompts, filter, questions and normalizer are adapted from [subliminal-learning-scaling-law](https://github.com/jeqcho/subliminal-learning-scaling-law) by Jay Chooi, used with permission under MIT. [`NOTICE`](NOTICE) lists exactly what was ported.

## Citation

This is an ongoing research project. Please cite the current version of our article ([Kitkana and Arora, 2026](https://arxiv.org/abs/2604.25779)) and this repository where appropriate.
