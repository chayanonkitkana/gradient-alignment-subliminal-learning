"""Shared helpers: MNIST loading, flat gradients, cosine similarity, linear CKA."""
from __future__ import annotations

import torch
from torchvision import datasets


def load_mnist(root: str):
    """MNIST as float tensors scaled to [-1, 1] (same as Normalize((0.5,), (0.5,)))."""
    tr = datasets.MNIST(root, train=True, download=True)
    te = datasets.MNIST(root, train=False, download=True)
    scale = lambda d: d.float().div(255).mul(2).sub(1)[:, None]
    return scale(tr.data), tr.targets, scale(te.data), te.targets


def flat(tensors) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def grad_vector(loss: torch.Tensor, params) -> torch.Tensor:
    """Flattened gradient of `loss` w.r.t. `params`; unused parameters get zeros. Keeps the graph."""
    params = list(params)
    grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return flat([torch.zeros_like(p) if g is None else g for g, p in zip(grads, params)])


def cosine(u: torch.Tensor, v: torch.Tensor) -> float:
    return (u @ v / (u.norm() * v.norm() + 1e-12)).item()


def linear_cka(a: torch.Tensor, b: torch.Tensor) -> float:
    """Linear CKA (Kornblith et al. 2019) between activation matrices of shape (n, d1) and (n, d2)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return ((b.T @ a).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm())).item()


def trace_accuracy(sim: list[list[float]]) -> float:
    """sim[i][j] = similarity of student i to teacher j. Fraction of students whose best match is their own teacher."""
    return sum(max(range(len(row)), key=row.__getitem__) == i for i, row in enumerate(sim)) / len(sim)
