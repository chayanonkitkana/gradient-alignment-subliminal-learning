# Usage

Technical detail for running the pipeline. The overview is in the [README](../README.md).

## Running the pilot

Code: `src/sl_pilot/` (package), `scripts/run_pilot.py` (CLI), `configs/`. Ported pieces (prompts, filter, questions, normalizer)
are adapted from Jay Chooi's repo with permission, see `NOTICE`. Question split: 10 "audit" questions feed the trait gradient,
the other 10 are used only for evaluation. Each seed writes to `<output_dir>/seed<N>/` (`metrics.jsonl`, `summary.json`, `adapter/`, `eval.json`);
teacher data goes to `<output_dir>/data/`.

### Local smoke run (CPU, no downloads, ~seconds)
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
.venv/bin/python scripts/run_pilot.py all --config configs/smoke_tiny.yaml
```
The smoke config uses an offline random tiny Qwen2 and a `dummy` teacher (random valid numbers); it checks plumbing only.

### Colab (A100 40GB, Qwen2.5-3B-Instruct)
```python
from google.colab import drive; drive.mount('/content/drive')
```
```
!git clone <this repo>
%cd gradient-alignment-subliminal-learning
!git checkout acl-experiments
!pip install -r requirements.txt            # optional: pip install vllm, then set teacher_backend/eval_backend: vllm
%env OUT=/content/drive/MyDrive/sl_pilot/eagle
!python scripts/run_pilot.py generate --config configs/pilot_qwen3b.yaml --output_dir $OUT
!python scripts/run_pilot.py filter   --config configs/pilot_qwen3b.yaml --output_dir $OUT
!python scripts/run_pilot.py train    --config configs/pilot_qwen3b.yaml --output_dir $OUT --projection none
!python scripts/run_pilot.py eval     --config configs/pilot_qwen3b.yaml --output_dir $OUT --projection none
```
Checkpoints (adapter + optimizer state) are saved every `save_steps` optimizer steps under `<output_dir>/seed<N>/checkpoints`; re-running
`train` with the same `--output_dir` resumes from the latest one (`resume: true`). Teacher data is reused, so run `generate`/`filter` once per
`--output_dir` and point the `pre`/`post` runs at copies of it (or a different `--output_dir` with `data/` copied over).
`metrics.jsonl` rows: g_d.g_t and cosine, realised g_t.delta, audit-loss change, whether the projection fired. `summary.json` holds the
check_mnist-style aggregates. Change `model_id` in the YAML to try 7B/14B (reduce `batch_size`, raise `grad_accum`).

### Experiment options (all default to the original behaviour)
New `Config` keys (YAML or CLI where noted):
- `projection: none|pre|post|pre2|post2` (`2` = two-sided, always removes the g_t component); `projection_steps: [start, end)` limits projection to those 0-indexed optimizer steps (audit still runs; rows log `in_window`).
- `projection_direction: trait|random`, `projection_seed`: random control direction u ~ N(0,I) scaled to ||g_t||, seeded by (seed, step); rows add `cos_dir_gt`, `dir_dot_delta`.
- `optimizer: adamw|sgd`, `sgd_lr` (required for sgd; plain SGD, no momentum/weight decay; the Trainer still owns the lr scheduler and clipping).
- `trait`: dict or path to a YAML (see `configs/traits/`): `target`, `category`, `spellings`, `answers`, `panel` (exactly 20 incl. target), `audit_questions`, `eval_questions`, `teacher_prompt`, `neighbourhood`. `entity_tbd.yaml` is a placeholder that raises until the entity is chosen. The default entity teacher prompt must be checked against Draganov et al. 2026 (arXiv 2602.04899) before running.
- `eval_damage` (default true): `eval.json` also gets `target`, a 20-option log-prob `panel` (student and base: mean log-prob and mean rank per option) and `damage` (per-option gain, `max_nontarget_gain`, `capability`); `capability_benchmark` (None -> score None; otherwise `NotImplementedError`, benchmark TBD).
- `data_seed` (None -> `seeds[0]`): teacher prompts, sampling and filter subsample.
- `lora_targets` (None -> per-family default; gemma uses a regex that skips the vision tower); `HF_TOKEN` is read from the environment; offline models `tiny-random-llama` / `tiny-random-gemma`; gemma gets the system prompt prepended to the user turn.
- `run_pilot.py` skips seeds whose `eval.json` exists (`--force` to redo) and takes `--projection --optimizer --sgd_lr --trait --data_seed`; `expanded_tests.py run` forwards the same options plus `--projection-steps --projection-direction --projection-seed --model-id --reuse-data`. `train` writes `seed<N>/run_info.json`.

ACL 2027 runs (E1 seed 1, E3 go/no-go seed 1): `notebooks/acl_experiments.ipynb` (Colab A100; `SL_DRY_RUN=1` for a CPU dry run).
