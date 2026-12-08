import torch

from sl_pilot.alignment import assign_flat, cosine, flatten, post_project, pre_project


def _vecs():
    torch.manual_seed(0)
    return torch.randn(1000, dtype=torch.float64), torch.randn(1000, dtype=torch.float64)


def test_post_fires_and_orthogonalises():
    g, d = _vecs()
    d = d - (d @ g) / (g @ g) * g - 0.3 * g  # g.d < 0
    out, fired = post_project(g, d)
    assert fired and abs(float(g @ out)) < 1e-6 * float(g.norm() * out.norm())


def test_post_unchanged_when_not_fired():
    g, d = _vecs()
    d = d - (d @ g) / (g @ g) * g + 0.3 * g  # g.d > 0
    out, fired = post_project(g, d)
    assert not fired and torch.equal(out, d)


def test_pre_fires_and_orthogonalises():
    g_t, g_d = _vecs()
    g_d = g_d - (g_d @ g_t) / (g_t @ g_t) * g_t + 0.5 * g_t  # g_d.g_t > 0
    out, fired = pre_project(g_d, g_t)
    assert fired and abs(float(out @ g_t)) < 1e-6 * float(g_t.norm() * out.norm())


def test_pre_unchanged_when_not_fired():
    g_t, g_d = _vecs()
    g_d = g_d - (g_d @ g_t) / (g_t @ g_t) * g_t - 0.5 * g_t
    out, fired = pre_project(g_d, g_t)
    assert not fired and torch.equal(out, g_d)


def test_flatten_assign_roundtrip():
    src = [torch.randn(3, 4), torch.randn(5)]
    v = flatten(src)
    new = [torch.zeros(3, 4), torch.zeros(5)]
    assign_flat(v, new)
    assert all(torch.allclose(a, b) for a, b in zip(src, new))
    assert abs(cosine(v, v) - 1) < 1e-9


def test_two_sided_orthogonalises_both_signs():
    g, d = _vecs()
    base = d - (d @ g) / (g @ g) * g
    for sign in (-0.3, 0.3):
        v = base + sign * g
        out, fired = post_project(g, v, two_sided=True)
        assert fired and abs(float(g @ out)) < 1e-6 * float(g.norm() * out.norm())
        out, fired = pre_project(v, g, two_sided=True)
        assert fired and abs(float(g @ out)) < 1e-6 * float(g.norm() * out.norm())
