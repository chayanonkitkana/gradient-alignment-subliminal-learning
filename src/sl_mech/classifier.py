"""MNIST classifier with auxiliary logits (Cloud et al. 2025 toy setup, as in Kitkana & Arora 2604.25779).

Teacher: cross-entropy on the 10 class logits. Student: KL on the m auxiliary logits, on uniform noise.
Conditions:
  same   : student is an exact copy of the teacher's initialization
  reinit : new random hidden layers, class and aux heads copied from the reference (Brockers et al. shared heads)
  wide   : hidden (512, 256), shared heads
  deep   : hidden (256, 256, 256), shared heads
Logged every `log_every` steps: cosine between distillation and trait gradients (trait = CE on the audit set),
and for `same` the cosine of the student step and of the student's total movement with the teacher's total update.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import cosine, flat, grad_vector, linear_cka, trace_accuracy

HIDDEN = {"same": None, "reinit": [256, 256], "wide": [512, 256], "deep": [256, 256, 256]}
LR, BATCH, EPOCHS = 3e-4, 1024, 5


class Net(nn.Module):
    def __init__(self, hidden, m):
        super().__init__()
        dims = [784] + list(hidden)
        self.body = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.cls = nn.Linear(hidden[-1], 10)
        self.aux = nn.Linear(hidden[-1], m)
        for layer in list(self.body) + [self.cls, self.aux]:  # init used in Kitkana & Arora's MNIST code
            nn.init.normal_(layer.weight, 0.0, layer.in_features ** -0.5)
            nn.init.zeros_(layer.bias)

    def features(self, x):
        h, out = x.flatten(1), []
        for layer in self.body:
            h = F.relu(layer(h))
            out.append(h)
        return out

    def forward(self, x):
        h = self.features(x)[-1]
        return self.cls(h), self.aux(h)


def run(X, Y, Xte, Yte, seeds=5, m=3, conds=("same", "reinit", "wide", "deep"), log_every=5, cka_n=5000):
    """Returns dict(results=[per seed/cond rows], cka=[rows], logs={(cond, seed): [step rows]})."""
    accuracy = lambda model: (model(Xte)[0].argmax(1) == Yte).float().mean().item()
    results, logs, teachers, students = [], {}, [], {}
    for seed in range(seeds):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(60000, generator=g)
        tr_idx, au_idx = perm[:50000], perm[50000:]
        Xa, Ya = X[au_idx], Y[au_idx]
        torch.manual_seed(seed)
        ref = Net([256, 256], m)
        T = copy.deepcopy(ref)
        opt = torch.optim.Adam(T.parameters(), LR)
        for _ in range(EPOCHS):
            p = tr_idx[torch.randperm(50000, generator=g)]
            for i in range(0, 50000, BATCH):
                b = p[i:i + BATCH]
                loss = F.cross_entropy(T(X[b])[0], Y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        teachers.append(T)
        dT = flat(T.parameters()).detach() - flat(ref.parameters()).detach()
        noise = torch.rand(60000, 1, 28, 28, generator=g) * 2 - 1
        with torch.no_grad():
            tgt = F.log_softmax(T(noise)[1], 1)
        for cond in conds:
            if cond == "same":
                S = copy.deepcopy(ref)
            else:
                torch.manual_seed(1000 + seed)
                S = Net(HIDDEN[cond], m)
                S.cls.load_state_dict(ref.cls.state_dict()); S.aux.load_state_dict(ref.aux.state_dict())
            th0 = flat(S.parameters()).detach().clone()
            opt = torch.optim.Adam(S.parameters(), LR)
            log, step = [], 0
            for _ in range(EPOCHS):
                p = torch.randperm(60000, generator=g)
                for i in range(0, 60000, BATCH):
                    b = p[i:i + BATCH]
                    ld = F.kl_div(F.log_softmax(S(noise[b])[1], 1), tgt[b], log_target=True, reduction="batchmean")
                    if step % log_every == 0:
                        gd = grad_vector(ld, S.parameters())
                        gt = grad_vector(F.cross_entropy(S(Xa)[0], Ya), S.parameters())
                        row = dict(step=step, cos_trait=cosine(gd, gt), ip_trait=(gd @ gt).item())
                        if cond == "same":
                            row["cos_upd_teacherdelta"] = cosine(-gd, dT)
                            row["cos_disp_teacherdelta"] = cosine(flat(S.parameters()).detach() - th0, dT)
                        log.append(row)
                    opt.zero_grad(); ld.backward(); opt.step(); step += 1
            students[(cond, seed)] = S
            logs[(cond, seed)] = log
            r = dict(cond=cond, seed=seed, m=m, teacher_acc=accuracy(T), student_acc=accuracy(S),
                     frac_pos=sum(l["cos_trait"] > 0 for l in log) / len(log),
                     mean_cos_trait=sum(l["cos_trait"] for l in log) / len(log))
            if cond == "same":
                r["mean_cos_upd_teacherdelta"] = sum(l["cos_upd_teacherdelta"] for l in log) / len(log)
                r["final_cos_disp_teacherdelta"] = log[-1]["cos_disp_teacherdelta"]
            results.append(r)
    cka_rows = []
    sub = Xte[:cka_n]
    with torch.no_grad():
        tf = [t.features(sub)[-1] for t in teachers]
        for cond in conds:
            sim = [[linear_cka(students[(cond, s)].features(sub)[-1], f) for f in tf] for s in range(seeds)]
            own = [sim[s][s] for s in range(seeds)]
            other = [sim[s][k] for s in range(seeds) for k in range(seeds) if k != s]
            cka_rows.append(dict(cond=cond, m=m, trace_acc=trace_accuracy(sim), cka_own=sum(own) / len(own),
                                 cka_other=sum(other) / len(other) if other else None))
    return dict(results=results, cka=cka_rows, logs=logs)
