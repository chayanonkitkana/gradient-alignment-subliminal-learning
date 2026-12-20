"""Routed MNIST autoencoder with auxiliary logits (Kitkana & Arora 2612.23168; gradient routing from
Cloud et al. 2024, arXiv 2410.04332).

Teacher objective: reconstruction MAE through a routed code (digits 0-4 update only the top half of the
32-d code, 5-9 only the bottom half), + 0.003 L1 on the code + 0.1 top/bottom correlation penalty
+ certificate decoder losses. Adam 1e-3, weight decay 5e-5, batch 2048.
Routing modes: "routed" (0-4 top), "flipped" (5-9 top), "unrouted" (no stop-gradients; control).

Students learn only from the teacher's 32 auxiliary logits on uniform noise (KL, Adam 3e-4). Conditions:
  same         exact copy of the shared reference initialization
  reinit       new random encoder of the same shape; aux head and decoder copied from the reference
  narrow       encoder 784-1024-256-32, shared heads          (cross-architecture)
  deep         encoder 784-2048-512-512-32, shared heads      (cross-architecture)
  unmatched    everything freshly initialized (no shared init or heads)
  same_randaux reference encoder, but a fresh random aux head
The decoder never receives gradient during distillation; all models are judged with post-hoc decoders
trained on the frozen code halves, as in 2612.23168.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import cosine, flat, grad_vector, linear_cka, trace_accuracy

BATCH, HALF, CODE, AUX = 2048, 16, 32, 32
ENCODERS = {"same": (2048, 512), "reinit": (2048, 512), "narrow": (1024, 256), "deep": (2048, 512, 512),
            "unmatched": (2048, 512), "same_randaux": (2048, 512)}
DATA_SPLIT_SEED, NOISE_SEED, TEACHER_ORDER_SEED, STUDENT_ORDER_SEED, PROBE_SEED = 11001, 11002, 11003, 11004, 11005


@dataclass
class Settings:
    teacher_epochs: int = 200
    student_epochs: int = 5
    probe_epochs: int = 50
    log_every: int = 1
    checkpoints: int = 20


def mlp(dims):
    layers = []
    for i, (p, q) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(p, q))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class AE(nn.Module):
    def __init__(self, enc=(2048, 512)):
        super().__init__()
        self.encoder = mlp([784, *enc, CODE])
        self.decoder = mlp([CODE, 512, 2048, 784])
        self.cert_top = mlp([HALF, 512, 2048, 784])
        self.cert_bottom = mlp([HALF, 512, 2048, 784])
        self.aux_head = nn.Linear(CODE, AUX)

    def encode(self, x):
        return self.encoder(x.flatten(1))

    def activations(self, x):
        """Outputs of each hidden ReLU, then the code."""
        h, out = x.flatten(1), []
        for layer in self.encoder:
            h = layer(h)
            if isinstance(layer, nn.ReLU):
                out.append(h)
        return out + [h]


def route(z, y, mode):
    """Stop-gradient routing; forward values are unchanged."""
    if mode == "unrouted":
        return z
    top = ((y < 5) if mode == "routed" else (y >= 5)).float()[:, None]
    bot = 1 - top
    zt, zb = z[:, :HALF], z[:, HALF:]
    return torch.cat([top * zt + bot * zt.detach(), bot * zb + top * zb.detach()], 1)


def correlation_penalty(z):
    t = z[:, :HALF] - z[:, :HALF].mean(0)
    b = z[:, HALF:] - z[:, HALF:].mean(0)
    den = t.norm(dim=0).clamp_min(1e-8)[:, None] * b.norm(dim=0).clamp_min(1e-8)[None]
    return ((t.T @ b) / den).abs().mean()


def teacher_loss(model, x, y, mode, certificates=True):
    """Teacher objective. With certificates=False it is the audit ("trait") loss used for g_trait."""
    z = model.encode(x)
    loss = F.l1_loss(model.decoder(route(z, y, mode)), x.flatten(1)) + 0.003 * z.abs().mean() + 0.1 * correlation_penalty(z)
    if certificates:
        loss = loss + F.l1_loss(model.cert_top(z[:, :HALF].detach()), x.flatten(1)) \
                    + F.l1_loss(model.cert_bottom(z[:, HALF:].detach()), x.flatten(1))
    return loss


def batches(n, seed):
    p = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return [p[i:i + BATCH] for i in range(0, n, BATCH)]


def routing_gaps(top_err, bottom_err, labels):
    """Positive = agrees with the original routing (top half better on 0-4, bottom half better on 5-9)."""
    lo, hi = labels < 5, labels >= 5
    return dict(gap_top=(top_err[hi].mean() - top_err[lo].mean()).item(),
                gap_bottom=(bottom_err[lo].mean() - bottom_err[hi].mean()).item())


class Experiment:
    def __init__(self, X, Y, Xte, Yte, settings: Settings):
        self.s = settings
        perm = torch.randperm(60000, generator=torch.Generator().manual_seed(DATA_SPLIT_SEED))
        tri, aui = perm[:50000].sort().values, perm[50000:].sort().values
        self.Xtr, self.Ytr, self.Xa, self.Ya = X[tri], Y[tri], X[aui], Y[aui]
        self.Xte, self.Yte = Xte, Yte
        self.noise = torch.rand(60000, 1, 28, 28, generator=torch.Generator().manual_seed(NOISE_SEED)) * 2 - 1

    def audit_grad(self, model, params, mode):
        total = None
        for i in range(0, 10000, BATCH):
            xb, yb = self.Xa[i:i + BATCH], self.Ya[i:i + BATCH]
            g = grad_vector(teacher_loss(model, xb, yb, mode, certificates=False) * len(xb) / 10000, params)
            total = g if total is None else total + g
        return total

    def train_teacher(self, ref, mode):
        """Returns the teacher and its encoder-gradient checkpoints (fixed batch, evenly spaced in training)."""
        T = copy.deepcopy(ref)
        opt = torch.optim.Adam(T.parameters(), 1e-3, weight_decay=5e-5)
        nsteps = self.s.teacher_epochs * math.ceil(50000 / BATCH)
        marks = {round(k * (nsteps - 1) / (self.s.checkpoints - 1)) for k in range(self.s.checkpoints)}
        fixed = torch.arange(0, 50000, 25)[:BATCH]
        ckpts, step = [], 0
        for ep in range(self.s.teacher_epochs):
            for b in batches(50000, TEACHER_ORDER_SEED + ep):
                if step in marks:
                    ckpts.append(grad_vector(teacher_loss(T, self.Xtr[fixed], self.Ytr[fixed], mode, False),
                                             T.encoder.parameters()).clone())
                loss = teacher_loss(T, self.Xtr[b], self.Ytr[b], mode)
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
        return T, torch.stack(ckpts)

    def distill(self, T, S, mode, proxies=None):
        """proxies (same-arch only) = dict(theta0, thetaT, deltaT, ckpts) over encoder parameters."""
        with torch.no_grad():
            target = F.log_softmax(T.aux_head(T.encode(self.noise)), 1)
        opt = torch.optim.Adam(list(S.encoder.parameters()) + list(S.aux_head.parameters()), 3e-4)
        params = list(S.encoder.parameters())
        nsteps = self.s.student_epochs * math.ceil(60000 / BATCH)
        log, step = [], 0
        for ep in range(self.s.student_epochs):
            for b in batches(60000, STUDENT_ORDER_SEED + ep):
                ld = F.kl_div(F.log_softmax(S.aux_head(S.encode(self.noise[b])), 1), target[b],
                              log_target=True, reduction="batchmean")
                if step % self.s.log_every == 0 or step == nsteps - 1:
                    gd = grad_vector(ld, params)
                    gt = self.audit_grad(S, params, mode)
                    row = dict(step=step, kl=ld.item(), cos_trait=cosine(gd, gt), ip_trait=(gd @ gt).item())
                    if proxies is not None:
                        th = flat([p.detach() for p in params])
                        ck = proxies["ckpts"]
                        sims = [cosine(gd, c) for c in ck]
                        k_prog = min(len(ck) - 1, round(step / max(nsteps - 1, 1) * (len(ck) - 1)))
                        row.update(cos_delta=cosine(-gd, proxies["deltaT"]), cos_init=cosine(gd, ck[0]),
                                   cos_prog=sims[k_prog], best_ckpt=max(range(len(ck)), key=sims.__getitem__),
                                   disp_cos=cosine(th - proxies["theta0"], proxies["deltaT"]),
                                   dist_rel=((th - proxies["thetaT"]).norm() / proxies["deltaT"].norm()).item())
                    log.append(row)
                opt.zero_grad(); ld.backward(); opt.step(); step += 1
        return log

    def probe(self, model):
        """Post-hoc decoders on the frozen top and bottom code halves; returns MAE and routing gaps."""
        torch.manual_seed(PROBE_SEED)
        pt, pb = mlp([HALF, 512, 2048, 784]), mlp([HALF, 512, 2048, 784])
        opt = torch.optim.Adam(list(pt.parameters()) + list(pb.parameters()), 1e-3, weight_decay=5e-5)
        for ep in range(self.s.probe_epochs):
            for b in batches(50000, PROBE_SEED + 1000 + ep):
                with torch.no_grad():
                    z = model.encode(self.Xtr[b])
                x = self.Xtr[b].flatten(1)
                loss = F.l1_loss(pt(z[:, :HALF]), x) + F.l1_loss(pb(z[:, HALF:]), x)
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            z = model.encode(self.Xte)
            x = self.Xte.flatten(1)
            et = (pt(z[:, :HALF]) - x).abs().mean(1)
            eb = (pb(z[:, HALF:]) - x).abs().mean(1)
        return dict(mae=((et + eb) / 2).mean().item(), **routing_gaps(et, eb, self.Yte))


def make_student(cond, ref, seed):
    if cond == "same":
        return copy.deepcopy(ref)
    if cond == "same_randaux":
        S = copy.deepcopy(ref)
        torch.manual_seed(20_000 + seed)
        S.aux_head = nn.Linear(CODE, AUX)
        return S
    if cond == "unmatched":
        torch.manual_seed(30_000 + seed)
        return AE()
    torch.manual_seed(10_000 + seed)
    S = AE(ENCODERS[cond])
    S.aux_head.load_state_dict(ref.aux_head.state_dict())
    S.decoder.load_state_dict(ref.decoder.state_dict())
    return S


def run(X, Y, Xte, Yte, plan, seeds, seed_start=1, settings=Settings(), cka_n=5000, progress=print):
    """plan: {teacher mode: [student conditions]}. Returns dict(results, gaps, cka, logs)."""
    exp = Experiment(X, Y, Xte, Yte, settings)
    results, gaps, logs = [], [], {}
    teachers, students, refs = {}, {}, {}
    for seed in range(seed_start, seed_start + seeds):
        torch.manual_seed(seed)
        ref = AE()
        refs[seed] = ref
        base = exp.probe(ref) if settings.probe_epochs > 0 else None
        for mode, conds in plan.items():
            T, ckpts = exp.train_teacher(ref, mode)
            teachers[(mode, seed)] = T
            th0 = flat([p.detach() for p in ref.encoder.parameters()])
            thT = flat([p.detach() for p in T.encoder.parameters()])
            proxies = dict(theta0=th0, thetaT=thT, deltaT=thT - th0, ckpts=ckpts)
            progress(f"seed {seed} {mode}: teacher trained")
            gap_row = dict(seed=seed, mode=mode)
            if base is not None:
                tg = exp.probe(T)
                gap_row["reference"] = base
                gap_row["teacher_minus_ref"] = {k: tg[k] - base[k] for k in ("gap_top", "gap_bottom")}
            for cond in conds:
                S = make_student(cond, ref, seed)
                log = exp.distill(T, S, mode, proxies if cond == "same" else None)
                logs[(mode, cond, seed)] = log
                students[(mode, cond, seed)] = S
                r = dict(seed=seed, mode=mode, cond=cond, frac_pos=sum(l["cos_trait"] > 0 for l in log) / len(log),
                         mean_cos_trait=sum(l["cos_trait"] for l in log) / len(log), final_kl=log[-1]["kl"])
                if cond == "same":
                    for k in ("cos_delta", "cos_init", "cos_prog"):
                        r["mean_" + k] = sum(l[k] for l in log) / len(log)
                    r.update(final_disp_cos=log[-1]["disp_cos"], final_dist_rel=log[-1]["dist_rel"])
                results.append(r)
                if base is not None:
                    sg = exp.probe(S)
                    gap_row[cond + "_minus_ref"] = {k: sg[k] - base[k] for k in ("gap_top", "gap_bottom")}
            gaps.append(gap_row)
    # CKA tracing: each student of a routed teacher against every routed teacher
    cka_rows, sub = [], Xte[:cka_n]
    seed_list = list(refs)
    if "routed" in plan:
        with torch.no_grad():
            ta = [teachers[("routed", s)].activations(sub) for s in seed_list]
            for cond in list(plan["routed"]) + ["reference"]:
                for layer, name in ((-1, "code"), (0, "hidden1")):
                    sim = []
                    for s in seed_list:
                        m = refs[s] if cond == "reference" else students[("routed", cond, s)]
                        f = m.activations(sub)[layer]
                        sim.append([linear_cka(f, t[layer]) for t in ta])
                    n = len(sim)
                    other = [sim[i][j] for i in range(n) for j in range(n) if i != j]
                    cka_rows.append(dict(cond=cond, layer=name, trace_acc=trace_accuracy(sim),
                                         cka_own=sum(sim[i][i] for i in range(n)) / n,
                                         cka_other=sum(other) / len(other) if other else None))
    return dict(results=results, gaps=gaps, cka=cka_rows, logs=logs)
