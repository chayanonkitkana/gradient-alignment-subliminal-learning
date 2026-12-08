"""Gradient-alignment helpers: flatten/restore parameters, dot/cosine, and the two projection rules.

The projection rules are copied from check_mnist.py (our MNIST re-implementation):
  pre : on the distillation gradient g_d before the optimizer step; fires when g_d . g_t > 0
        (a descent step along -g_d would lower the trait loss) and removes the g_t component.
  post: on the realised parameter delta after the optimizer step; fires when g_t . delta < 0
        (the step lowers the trait loss to first order) and removes the g_t component.
        The caller then restores theta_old + projected delta.
g_t is the trait-loss gradient (ascent direction of the trait loss).
two_sided=True (pre2/post2): remove the g_t component regardless of sign; fired is True whenever applied.
"""
import numpy as np
import torch

EPS = 1e-12


def flatten(tensors, dtype=torch.float64) -> torch.Tensor:
    """Concatenate tensors (None -> zeros is the caller's job) into one flat vector."""
    return torch.cat([t.detach().reshape(-1).to(dtype) for t in tensors])


@torch.no_grad()
def assign_flat(vec: torch.Tensor, params) -> None:
    """Copy a flat vector back into params in place."""
    i = 0
    for p in params:
        n = p.numel()
        p.copy_(vec[i:i + n].view_as(p).to(p.dtype))
        i += n


def dot(a, b) -> float:
    return float(a @ b)


def cosine(a, b) -> float:
    return float(a @ b / (a.norm() * b.norm() + 1e-30))


def pre_project(g_d, g_t, eps=EPS, two_sided=False):
    """Returns (projected g_d, fired)."""
    d = float(g_d @ g_t)
    if d > 0 or two_sided:
        return g_d - (d / (float(g_t @ g_t) + eps)) * g_t, True
    return g_d, False


def post_project(g_t, delta, eps=EPS, two_sided=False):
    """Returns (projected delta, fired)."""
    d = float(g_t @ delta)
    if d < 0 or two_sided:
        return delta - (d / (float(g_t @ g_t) + eps)) * g_t, True
    return delta, False


def random_direction(seed: int, step: int, like: torch.Tensor) -> torch.Tensor:
    """u ~ N(0, I) from a generator seeded with (seed, step), scaled to ||like||. Same (seed, step) -> same u (resume-safe)."""
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([int(seed), int(step)]).generate_state(1)[0]))  # torch truncates seeds to 32 bit
    u = torch.randn(like.numel(), generator=g, dtype=like.dtype)
    return (u / u.norm() * like.norm().cpu()).to(like.device)
