# gradient-alignment-subliminal-learning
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
!git checkout pilot-pipeline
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
