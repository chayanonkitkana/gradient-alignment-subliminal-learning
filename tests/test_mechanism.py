"""CPU unit tests for the toy-model mechanism code (no MNIST download needed)."""
import torch

from sl_mech import autoencoder as ae
from sl_mech.common import cosine, grad_vector, linear_cka, trace_accuracy


def test_routing_sends_low_digits_to_top_half_only():
    torch.manual_seed(0)
    z = torch.randn(4, ae.CODE, requires_grad=True)
    y = torch.tensor([0, 4, 5, 9])
    ae.route(z, y, "routed").sum().backward()
    g = z.grad
    assert torch.all(g[:2, :ae.HALF] == 1) and torch.all(g[:2, ae.HALF:] == 0)
    assert torch.all(g[2:, :ae.HALF] == 0) and torch.all(g[2:, ae.HALF:] == 1)


def test_flipped_routing_is_the_mirror_and_unrouted_passes_everything():
    z = torch.randn(4, ae.CODE, requires_grad=True)
    y = torch.tensor([0, 4, 5, 9])
    ae.route(z, y, "flipped").sum().backward()
    assert torch.all(z.grad[:2, ae.HALF:] == 1) and torch.all(z.grad[:2, :ae.HALF] == 0)
    z.grad = None
    ae.route(z, y, "unrouted").sum().backward()
    assert torch.all(z.grad == 1)


def test_routing_does_not_change_forward_values():
    z = torch.randn(6, ae.CODE)
    y = torch.tensor([0, 1, 2, 7, 8, 9])
    for mode in ("routed", "flipped", "unrouted"):
        assert torch.equal(ae.route(z, y, mode), z)


def test_gap_sign_convention():
    labels = torch.tensor([0, 1, 5, 6])
    # top half reconstructs 0-4 well, bottom half reconstructs 5-9 well -> both gaps positive
    top_err = torch.tensor([0.1, 0.1, 0.3, 0.3])
    bot_err = torch.tensor([0.3, 0.3, 0.1, 0.1])
    g = ae.routing_gaps(top_err, bot_err, labels)
    assert g["gap_top"] > 0 and g["gap_bottom"] > 0
    g = ae.routing_gaps(bot_err, top_err, labels)  # flipped split -> both negative
    assert g["gap_top"] < 0 and g["gap_bottom"] < 0


def test_cka_identity_and_invariance():
    torch.manual_seed(0)
    a = torch.randn(200, 16)
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    assert abs(linear_cka(a, a) - 1) < 1e-5
    assert abs(linear_cka(a, a @ q * 3.0 + 1.0) - 1) < 1e-4  # rotation, scale, shift
    assert linear_cka(a, torch.randn(200, 16)) < 0.5


def test_trace_accuracy():
    assert trace_accuracy([[0.9, 0.1], [0.2, 0.8]]) == 1.0
    assert trace_accuracy([[0.1, 0.9], [0.2, 0.8]]) == 0.5


def test_grad_vector_zero_fills_unused_and_cosine():
    lin, unused = torch.nn.Linear(3, 1), torch.nn.Linear(3, 1)
    g = grad_vector(lin(torch.ones(1, 3)).sum(), list(lin.parameters()) + list(unused.parameters()))
    assert g.shape[0] == 8 and torch.all(g[4:] == 0)
    assert abs(cosine(g, g) - 1) < 1e-6 and abs(cosine(g, -g) + 1) < 1e-6


def test_students_share_heads_only_where_intended():
    torch.manual_seed(1)
    ref = ae.AE()
    same, reinit, randaux, unmatched = (ae.make_student(c, ref, 1) for c in ("same", "reinit", "same_randaux", "unmatched"))
    eq = lambda a, b: all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert eq(same, ref)
    assert eq(reinit.aux_head, ref.aux_head) and eq(reinit.decoder, ref.decoder) and not eq(reinit.encoder, ref.encoder)
    assert eq(randaux.encoder, ref.encoder) and not eq(randaux.aux_head, ref.aux_head)
    assert not eq(unmatched.encoder, ref.encoder) and not eq(unmatched.aux_head, ref.aux_head)
    narrow = ae.make_student("narrow", ref, 1)
    assert narrow.encoder[0].out_features == 1024 and eq(narrow.aux_head, ref.aux_head)


def test_teacher_checkpoints_cover_encoder_parameters():
    torch.manual_seed(0)
    n = 60000
    X = torch.rand(n, 1, 28, 28) * 2 - 1
    Y = torch.randint(0, 10, (n,))
    s = ae.Settings(teacher_epochs=1, student_epochs=1, probe_epochs=0, log_every=10, checkpoints=3)
    exp = ae.Experiment(X, Y, X[:500], Y[:500], s)
    ref = ae.AE((64, 32))
    T, ck = exp.train_teacher(ref, "routed")
    assert ck.shape[0] == 3 and ck.shape[1] == sum(p.numel() for p in ref.encoder.parameters())
