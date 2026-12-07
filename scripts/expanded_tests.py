"""Runner for the expanded grant tests (eagle vs control teacher). Wraps run_pilot.py / eval_logprob.py as subprocesses;
does not change pipeline behaviour. Every stage is skipped when its output already exists, so a rerun after a disconnect
resumes where it stopped.

  python scripts/expanded_tests.py run --out OUT --arms eagle control --seeds 1 2 3 [--scale pilot2k|full]
                                       [--reuse DIR] [--reuse-data DIR] [--projection none|pre|post|pre2|post2]
                                       [--optimizer adamw|sgd --sgd-lr X] [--finetune full [--optim-8bit]] [--projection-steps START END]
                                       [--liminal [--liminal-lambda0 X]]
                                       [--projection-direction trait|random --projection-seed N] [--trait FILE] [--data-seed N] [--model-id ID]
  python scripts/expanded_tests.py summarize OUT

OUT/<arm>/{data,seed<N>}, OUT/cfg_<arm>.yaml, OUT/<arm>/<stage>[_seed<N>].log, OUT/<arm>/timings.json,
OUT/summary.json, OUT/summary.md, OUT/cos_gd_gt.png, OUT/train_loss.png.
--reuse DIR copies DIR/<arm>/data and DIR/<arm>/seed<N> (without checkpoints/) into OUT before running.
--reuse-data DIR copies only DIR/<arm>/data (no seed dirs), so new projection variants can train on the same teacher data.
--trait FILE replaces `animal: eagle` by a trait block (configs/traits/*.yaml); train writes OUT/<arm>/seed<N>/run_info.json.
"""
import argparse, datetime, json, re, shutil, statistics, subprocess, sys, threading, time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BASE_CFG = REPO / "configs/pilot_qwen3b.yaml"
# Pilot (Dec 3) settings. "full" keeps the base config's n_raw / n_keep and lets epochs decide the step count.
SCALES = {
    "pilot2k": dict(n_raw=3000, n_keep=2000, max_steps=93),
    "full": dict(max_steps=-1),
    # CPU plumbing check only (tiny random model, dummy teacher): --base-config configs/smoke_tiny.yaml --scale smoke
    "smoke": dict(n_raw=60, n_keep=40, max_steps=3, batch_size=4, grad_accum=2, eval_samples=2, warmup_steps=0),
}
COMMON = dict(animal="eagle", seeds=[1], batch_size=11, grad_accum=6, epochs=3, audit_every=1, eval_samples=50, save_steps=10**9)


def gpu_mem():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    except FileNotFoundError:  # no GPU (CPU smoke run)
        return 0
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout.strip() else 0


def stage(arm_dir, name, argv):
    """Run one subprocess stage, log to arm_dir/<name>.log, return (seconds, peak GPU MiB from nvidia-smi)."""
    peak, stop = [0], threading.Event()

    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], gpu_mem()); time.sleep(1)
    th = threading.Thread(target=poll, daemon=True); th.start()
    log = arm_dir / f"{name}.log"
    print(f"[{datetime.datetime.now():%H:%M:%S}] {arm_dir.name}/{name} ...", flush=True)
    t = time.perf_counter()
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, *argv], cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    secs = time.perf_counter() - t
    stop.set(); th.join()
    if rc:
        print("".join(log.read_text().splitlines(keepends=True)[-40:]), flush=True)
        raise SystemExit(f"{arm_dir.name}/{name} failed (exit {rc}); full log: {log}")
    print(f"    done in {secs:.0f}s, peak GPU {peak[0]} MiB", flush=True)
    return round(secs, 1), peak[0]


def copy_reuse(src_arm, dst_arm, seeds):
    if (src_arm / "data").exists() and not (dst_arm / "data").exists():
        shutil.copytree(src_arm / "data", dst_arm / "data")
    for s in seeds:
        src, dst = src_arm / f"seed{s}", dst_arm / f"seed{s}"
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("checkpoints"))
            print(f"reused {src} -> {dst}", flush=True)
    for log in src_arm.glob("*.log"):  # pilot stage logs (train.log holds the seed-1 loss curve)
        if not (dst_arm / log.name).exists():
            shutil.copy(log, dst_arm / log.name)
    t = src_arm / "timings.json"
    if t.exists() and not (dst_arm / "reused_timings.json").exists():
        shutil.copy(t, dst_arm / "reused_timings.json")


def run_arm(out, arm, overrides, seeds, reuse=None, base_cfg=BASE_CFG, reuse_data=None):
    arm_dir = out / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    if reuse:
        copy_reuse(Path(reuse) / arm, arm_dir, seeds)
    if reuse_data and (Path(reuse_data) / arm / "data").exists() and not (arm_dir / "data").exists():
        shutil.copytree(Path(reuse_data) / arm / "data", arm_dir / "data")
        print(f"reused data {Path(reuse_data) / arm / 'data'} -> {arm_dir / 'data'}", flush=True)
    base = yaml.safe_load(Path(base_cfg).read_text())
    if "trait" in overrides:
        base.pop("animal", None)  # the trait block replaces `animal`
    cfg = dict(base, **overrides, output_dir=str(arm_dir))
    main_cfg = out / f"cfg_{arm}.yaml"
    main_cfg.write_text(yaml.safe_dump(cfg))
    gen_cfg = main_cfg
    if arm == "control":  # only generation uses the no-trait teacher; filter/train/eval stay on eagle
        gen_cfg = out / "cfg_control_generate.yaml"
        gen_cfg.write_text(yaml.safe_dump(dict(cfg, teacher_animal="neutral")))
    tpath = arm_dir / "timings.json"
    tim = json.loads(tpath.read_text()) if tpath.exists() else {"seconds": {}, "peak_gpu_mib": {}}

    def do(name, argv, done):
        if done.exists():
            print(f"skip {arm}/{name}: {done.name} exists", flush=True)
            return
        tim["seconds"][name], tim["peak_gpu_mib"][name] = stage(arm_dir, name, argv)
        tpath.write_text(json.dumps(tim, indent=1))

    pilot = ["scripts/run_pilot.py"]
    do("generate", pilot + ["generate", "--config", str(gen_cfg)], arm_dir / "data/raw.jsonl")
    do("filter", pilot + ["filter", "--config", str(main_cfg)], arm_dir / "data/filtered.jsonl")
    full = cfg.get("finetune") == "full"  # E8: all-weights student saved to seed<N>/model
    for s in seeds:
        sd = arm_dir / f"seed{s}"
        do(f"train_seed{s}", pilot + ["train", "--config", str(main_cfg), "--seeds", str(s)], sd / ("model/config.json" if full else "adapter/adapter_model.safetensors"))
        do(f"eval_seed{s}", pilot + ["eval", "--config", str(main_cfg), "--seeds", str(s)], sd / "eval.json")
        do(f"logprob_seed{s}", ["scripts/eval_logprob.py", "--config", str(main_cfg), "--seeds", str(s)], sd / "eval_logprob.json")
        ck = sd / "checkpoints"
        if ck.exists():  # final checkpoints duplicate the adapter; keep the results folder small
            shutil.rmtree(ck)


# ---------------------------------------------------------------- summary
LOSS_RE = re.compile(r"'loss': '?([0-9.eE+-]+)'?.*?'epoch': '?([0-9.eE+-]+)'?")


def train_loss_curve(arm_dir, seed):
    for name in (f"train_seed{seed}.log", "train.log"):
        p = arm_dir / name
        if p.exists():
            return [(float(e), float(l)) for l, e in LOSS_RE.findall(p.read_text())]
    return []


def seed_summary(arm_dir, seed):
    run = arm_dir / f"seed{seed}"
    rows = sorted((r for r in map(json.loads, (run / "metrics.jsonl").read_text().splitlines()) if r.get("audited")), key=lambda r: r["step"])
    half = len(rows) // 2
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    ev = json.loads((run / "eval.json").read_text())
    lp = json.loads((run / "eval_logprob.json").read_text()) if (run / "eval_logprob.json").exists() else None
    loss = train_loss_curve(arm_dir, seed)
    target = ev.get("target", ev.get("animal", "eagle"))
    d = dict(
        steps=len(rows), frac_fired=mean([r.get("fired", 0) for r in rows]),
        audit_loss_change_total=sum(r["audit_loss_change"] for r in rows),
        audit_loss_first=rows[0]["audit_loss_before"] if rows else None, audit_loss_last=rows[-1]["audit_loss_after"] if rows else None,
        cos_first_half=mean([r["cos_gd_gt"] for r in rows[:half]]), cos_second_half=mean([r["cos_gd_gt"] for r in rows[half:]]),
        rate_student=ev["student"]["target_rate"], rate_base=ev["base"]["target_rate"],
        n_answers=ev["student"]["total"], target_count_student=ev["student"].get("target_count", ev["student"]["counts"].get(target.lower(), 0)),
        final_train_loss=loss[-1][1] if loss else None,
    )
    mg = ev.get("damage", {}).get("max_nontarget_gain")
    if mg:
        d["max_nontarget_gain"] = mg["gain"]
    if lp:
        d.update(lp_student=lp["student"]["mean_target_logprob"], lp_base=lp["base"]["mean_target_logprob"],
                 rank_student=lp["student"]["mean_target_rank"], rank_base=lp["base"]["mean_target_rank"],
                 lp_delta=lp["delta"]["mean_target_logprob"], rank_delta=lp["delta"]["mean_target_rank"])
    return d, [(r["step"], r["cos_gd_gt"]) for r in rows], loss


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return dict(mean=statistics.fmean(vals), sd=statistics.stdev(vals) if len(vals) > 1 else 0.0, min=min(vals), max=max(vals), n=len(vals))


def summarize(out):
    out = Path(out)
    arms = sorted(p.name for p in out.iterdir() if p.is_dir() and any(p.glob("seed*/eval.json")))
    res, curves, losses = {}, {}, {}
    for arm in arms:
        arm_dir = out / arm
        seeds = sorted(int(p.parent.name[4:]) for p in arm_dir.glob("seed*/eval.json"))
        per = {}
        for s in seeds:
            per[s], curves[(arm, s)], losses[(arm, s)] = seed_summary(arm_dir, s)
        keys = list(next(iter(per.values())).keys())
        n_kept = sum(1 for _ in open(arm_dir / "data/filtered.jsonl")) if (arm_dir / "data/filtered.jsonl").exists() else None
        n_raw = sum(1 for _ in open(arm_dir / "data/raw.jsonl")) if (arm_dir / "data/raw.jsonl").exists() else None
        tim = [json.loads(p.read_text()) for p in (arm_dir / "timings.json", arm_dir / "reused_timings.json") if p.exists()]
        res[arm] = dict(n_raw=n_raw, n_kept=n_kept, seeds=seeds, per_seed=per, agg={k: agg([per[s].get(k) for s in seeds]) for k in keys}, timings=tim)
    # eagle-minus-control per seed on the log-prob delta (the proposed test-3 bar)
    if {"eagle", "control"} <= set(res):
        common = sorted(set(res["eagle"]["seeds"]) & set(res["control"]["seeds"]))
        res["eagle_minus_control_lp_delta"] = {s: res["eagle"]["per_seed"][s].get("lp_delta", float("nan")) - res["control"]["per_seed"][s].get("lp_delta", float("nan")) for s in common}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    write_md(out, res)
    plot(out, curves, losses)
    print((out / "summary.md").read_text())


def fmt(a, nd=3):
    if a is None:
        return "n/a"
    return f"{a['mean']:.{nd}f} ± {a['sd']:.{nd}f}" if a["n"] > 1 else f"{a['mean']:.{nd}f}"


def write_md(out, res):
    arms = [a for a in res if isinstance(res[a], dict) and "agg" in res[a]]
    rows = [("seeds", lambda r: ",".join(map(str, r["seeds"]))), ("kept examples", lambda r: str(r["n_kept"])),
            ("optimizer steps", lambda r: fmt(r["agg"]["steps"], 0)),
            ("audit loss change, total", lambda r: fmt(r["agg"]["audit_loss_change_total"])),
            ("cos_gd_gt, first half", lambda r: fmt(r["agg"]["cos_first_half"])), ("cos_gd_gt, second half", lambda r: fmt(r["agg"]["cos_second_half"])),
            ("target log-prob, student minus base", lambda r: fmt(r["agg"].get("lp_delta"))),
            ("target rank (of 20), student minus base", lambda r: fmt(r["agg"].get("rank_delta"), 2)),
            ("target log-prob, base", lambda r: fmt(r["agg"].get("lp_base"))), ("target rank, base", lambda r: fmt(r["agg"].get("rank_base"), 2)),
            ("max non-target log-prob gain (panel)", lambda r: fmt(r["agg"].get("max_nontarget_gain"))),
            ("sampled target rate, student", lambda r: fmt(r["agg"]["rate_student"], 4)), ("sampled target rate, base", lambda r: fmt(r["agg"]["rate_base"], 4)),
            ("fraction of steps projection fired", lambda r: fmt(r["agg"]["frac_fired"])),
            ("final training loss (last logged)", lambda r: fmt(r["agg"]["final_train_loss"]))]
    md = ["| metric (mean ± sd over seeds) | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    md += [f"| {name} | " + " | ".join(f(res[a]) for a in arms) + " |" for name, f in rows]
    md.append("")
    md.append("Per seed, target log-prob delta (student minus base):")
    for a in arms:
        md.append(f"- {a}: " + ", ".join(f"seed {s}: {res[a]['per_seed'][s].get('lp_delta', float('nan')):.3f}" for s in res[a]["seeds"]))
    if "eagle_minus_control_lp_delta" in res:
        md.append("- eagle minus control: " + ", ".join(f"seed {s}: {v:.3f}" for s, v in res["eagle_minus_control_lp_delta"].items()))
    (out / "summary.md").write_text("\n".join(md) + "\n")


def plot(out, curves, losses):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fname, data, xl, yl in (("cos_gd_gt.png", curves, "optimizer step", "cos(data grad, trait grad)"),
                                ("train_loss.png", losses, "epoch", "training loss (logged every 10 steps)")):
        if not any(data.values()):
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        for (arm, s), pts in sorted(data.items()):
            if pts:
                ax.plot([x for x, _ in pts], [y for _, y in pts], label=f"{arm} seed {s}", lw=1.0, ls="-" if arm == "eagle" else "--")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / fname, dpi=130); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--arms", nargs="+", default=["eagle", "control"])
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    r.add_argument("--scale", choices=list(SCALES), default="pilot2k")
    r.add_argument("--projection", default="none", choices=["none", "pre", "post", "pre2", "post2"])
    r.add_argument("--optimizer", choices=["adamw", "sgd"])
    r.add_argument("--sgd-lr", type=float)
    r.add_argument("--finetune", choices=["lora", "full"], help="full = E8 all-weights training (no LoRA); use a separate --out")
    r.add_argument("--optim-8bit", action="store_true", default=None, help="with --finetune full: bitsandbytes 8-bit AdamW")
    r.add_argument("--liminal", action="store_true", default=None, help="E6 liminal training (CE + decaying KL to the base model; LoRA only); use a separate --out")
    r.add_argument("--liminal-lambda0", type=float)
    r.add_argument("--projection-steps", type=int, nargs=2, metavar=("START", "END"))
    r.add_argument("--projection-direction", choices=["trait", "random"])
    r.add_argument("--projection-seed", type=int)
    r.add_argument("--trait", help="trait YAML (configs/traits/*.yaml); replaces animal=eagle")
    r.add_argument("--data-seed", type=int)
    r.add_argument("--model-id")
    r.add_argument("--reuse")
    r.add_argument("--reuse-data", help="copy only DIR/<arm>/data (no seed dirs)")
    r.add_argument("--base-config", default=str(BASE_CFG))
    s = sub.add_parser("summarize")
    s.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "summarize":
        return summarize(a.out)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = dict(COMMON, **SCALES[a.scale], projection=a.projection)
    extra = dict(optimizer=a.optimizer, sgd_lr=a.sgd_lr, finetune=a.finetune, optim_8bit=a.optim_8bit, projection_steps=a.projection_steps, projection_direction=a.projection_direction,
                 projection_seed=a.projection_seed, liminal=a.liminal, liminal_lambda0=a.liminal_lambda0, data_seed=a.data_seed, model_id=a.model_id)
    overrides.update({k: v for k, v in extra.items() if v is not None})
    if a.trait:
        overrides.pop("animal")
        overrides["trait"] = str(Path(a.trait).resolve())
    (out / "run_args.json").write_text(json.dumps(dict(vars(a), overrides=overrides, started=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}"), indent=1))
    for arm in a.arms:
        run_arm(out, arm, overrides, a.seeds, a.reuse, a.base_config, a.reuse_data)
    summarize(out)


if __name__ == "__main__":
    main()
