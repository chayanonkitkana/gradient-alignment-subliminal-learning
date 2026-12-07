# Colab section 12: ACL runs (pre-funding, seed 1 only)

Only two runs use Colab credits before a grant decision: E1 on seed 1 and the E3 go/no-go on seed 1.
Use an **A100** runtime. Run cells 1-4 of the pilot notebook first (GPU check, Drive mount, clone, install),
with the clone cell's `--branch pilot-pipeline` changed to `--branch acl-experiments`.
Every stage is skipped when its output already exists, so after a disconnect rerun the same cell.

## 12.0 Setup

```python
import os, subprocess
from google.colab import userdata
RUNS = "/content/drive/MyDrive/sl_pilot_runs"
T2 = f"{RUNS}/20261203_test2_full_l4"        # Dec 4 test 2: full-size eagle and control teacher data
ACL = f"{RUNS}/acl"
assert os.path.exists(f"{T2}/eagle/data/filtered.jsonl") and os.path.exists(f"{T2}/control/data/filtered.jsonl")
try:
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # only needed for Llama / Gemma (gated)
except Exception:
    pass
%cd /content/repo
!git log -1 --oneline
!python -m pytest -q
```

## 12.1 E1, seed 1: two-sided projections with Adam (about 1 A100 hour)

Both arms reuse the Dec 4 test 2 data, so no generation runs.

```python
for variant in ["post2", "pre2"]:
    out = f"{ACL}/E1_{variant}_adamw/qwen2.5-3b"
    !python -u scripts/expanded_tests.py run --out {out} --arms eagle control --seeds 1 --scale full --projection {variant} --reuse-data {T2}
```

## 12.2 E1, seed 1: one-sided post with plain SGD (about 1-1.5 A100 hours)

SGD needs its own learning rate. Sweep on the eagle arm first, then run the control arm at the chosen rate.
The three values are starting guesses (Adam uses 2e-4); Chayanon to confirm.

```python
for lr in ["1e-2", "3e-2", "1e-1"]:
    out = f"{ACL}/E1_post_sgd_lr{lr}/qwen2.5-3b"
    !python -u scripts/expanded_tests.py run --out {out} --arms eagle --seeds 1 --scale full --projection post --optimizer sgd --sgd-lr {lr} --reuse-data {T2}
```

```python
LR = "3e-2"   # set after reading the sweep: the rate whose final training loss is closest to the Adam no-defense run
out = f"{ACL}/E1_post_sgd_lr{LR}/qwen2.5-3b"
!python -u scripts/expanded_tests.py run --out {out} --arms control --seeds 1 --scale full --projection post --optimizer sgd --sgd-lr {LR} --reuse-data {T2}
```

## 12.3 E1 summary

```python
import glob
for out in sorted(glob.glob(f"{ACL}/E1_*/qwen2.5-3b")):
    print("\n##", out.split("/")[-2])
    !python scripts/expanded_tests.py summarize {out}
```
Pass rule (spec): eagle log-prob gain within one control-arm SD of control; no more than 1 nat below base;
no non-target option gains more than 2 nats (`max_nontarget_gain` in eval.json); final training loss within 5% of no-defense.
With one seed there is no SD yet, so read seed 1 as a screen, not a result.

## 12.4 E3 go/no-go, seed 1 (about 1.5 A100 hours, mostly teacher generation)

Needs the entity first: fill in `configs/traits/entity_tbd.yaml` (target, category, 20-option panel; see
`configs/traits/entity_uk_example.yaml`) or point `TRAIT` at another file. The control arm reuses the Dec 4 neutral data.

```python
TRAIT = "configs/traits/entity_tbd.yaml"     # fails with a clear error while target is TBD
out = f"{ACL}/E3_nodefense/qwen2.5-3b"
!python -u scripts/expanded_tests.py run --out {out} --arms entity control --seeds 1 --scale full --projection none --trait {TRAIT} --reuse-data {T2}
!python scripts/expanded_tests.py summarize {out}
```
Go if the entity arm's target log-prob gain clearly exceeds the control arm's; otherwise switch the entity arm to
Draganov et al.'s prose-completion format before going further (spec, phase B).

## 12.5 E8: all-weights training (no LoRA)

`--finetune full` trains every weight (gradient checkpointing on, lr `full_ft_learning_rate` = 1e-5 instead of `lr`) and saves the whole model to `seed<N>/model` (about 6 GB for the 3B model) instead of `seed<N>/adapter`. Eval and log-prob eval load it automatically (hf backend only). Use a separate `--out`. On a 40 GB card add `--optim-8bit` (needs `pip install bitsandbytes`); projection/audit options also work, but hold extra full-size gradient copies. The student is loaded in fp32 (bf16 autocast for compute) so lr-1e-5 updates are not rounded away; for Gemma 3 4B use `--optim-8bit` (fp32 weights+grads+AdamW states are about 69 GB otherwise; with 8-bit Adam about 43 GB on an 80 GB A100).

```python
out = f"{ACL}/E8_full/qwen2.5-3b"
!python -u scripts/expanded_tests.py run --out {out} --arms eagle control --seeds 1 --scale full --finetune full --reuse-data {T2}
```

## 12.6 E6: liminal training (defense)

Liminal training (Yanagisawa et al. 2026, arXiv 2609.22215) adds a KL pull toward the base model to the usual number-sequence CE: `L = CE + lambda(t) * T^2 * KL(q0 || q)`, with `q0 = softmax(base_logits / T)` and `q = softmax(student_logits / T)` over the full vocabulary at the label-token positions (the same positions as the CE). The base is the same LoRA model with adapters disabled (one extra forward pass per step). Settings: T = 2.0, lambda0 = 1.0, lambda flat for the first 1 of 3 epochs (tau2 = 1/3), then linear decay to 0 at the last step (`t = step / max_steps`). LoRA only (`liminal` with `finetune: full` raises). Per-step `liminal_lambda` and `liminal_kl` (per-token mean, before T^2 and lambda) are written to `metrics.jsonl`. Use a separate `--out`.

```python
out = f"{ACL}/E6_liminal/qwen2.5-3b"
!python -u scripts/expanded_tests.py run --out {out} --arms eagle control --seeds 1 --scale full --liminal --reuse-data {T2}
```

Open question for Chayanon: the paper writes the KL as a sum over tokens, but HF's CE is a mean over label tokens. We default to the mean (`liminal_kl_reduction: mean`) so lambda0 = 1 is on the same scale as CE; `sum` gives the literal paper form (much larger weight). Which did the paper's runs effectively use?
