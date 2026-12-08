import json

import pytest

from sl_pilot.config import Config
from sl_pilot.train import train
from test_train_tiny import make_cfg


def rows_of(run):
    return [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]


def with_(cfg, **kw):
    return Config(**{**cfg.__dict__, **kw})


@pytest.mark.parametrize("mode", ["pre2", "post2"])
def test_two_sided_modes_train(tmp_path, mode):
    rows = rows_of(train(make_cfg(tmp_path, mode), 0))
    assert len(rows) == 3 and all(r["fired"] == 1 and r["in_window"] for r in rows)
    if mode == "post2":
        assert all(abs(r["gt_dot_delta"]) < 1e-6 for r in rows)


def test_sgd_trains_and_requires_lr(tmp_path):
    cfg = make_cfg(tmp_path, "none")
    with pytest.raises(ValueError):
        with_(cfg, optimizer="sgd")
    run = train(with_(cfg, optimizer="sgd", sgd_lr=0.05), 0)
    assert len(rows_of(run)) == 3 and (run / "adapter").exists()


def test_sgd_resume(tmp_path):
    cfg = with_(make_cfg(tmp_path, "post2"), optimizer="sgd", sgd_lr=0.05, max_steps=2, save_steps=1)
    run = train(cfg, 0)
    train(with_(cfg, max_steps=3), 0)  # resumes from checkpoint-2
    assert [r["step"] for r in rows_of(run)] == [0, 1, 2]


def test_projection_window(tmp_path):
    rows = rows_of(train(with_(make_cfg(tmp_path, "post2"), projection_steps=[1, 2]), 0))
    assert [r["in_window"] for r in rows] == [False, True, False]
    assert [r["fired"] for r in rows] == [0, 1, 0]


@pytest.mark.parametrize("bad", [[1], [1, 2, 3], [2, 2], [3, 1], [0.5, 2]])
def test_projection_steps_validation(bad):
    with pytest.raises(ValueError):
        Config(projection_steps=bad)


def test_random_direction_reproducible_and_scaled():
    import torch
    from sl_pilot.alignment import random_direction
    g = torch.randn(500, dtype=torch.float64) * 3
    u = random_direction(0, 5, g)
    assert torch.equal(u, random_direction(0, 5, g)) and not torch.equal(u, random_direction(0, 6, g)) and not torch.equal(u, random_direction(1, 5, g))
    assert abs(float(u.norm() - g.norm())) < 1e-9


@pytest.mark.parametrize("mode", ["post2", "pre2"])
def test_random_direction_train(tmp_path, mode):
    rows = rows_of(train(with_(make_cfg(tmp_path, mode), projection_direction="random", projection_seed=3), 0))
    assert all("cos_dir_gt" in r and r["fired"] == 1 for r in rows) and all(abs(r["cos_dir_gt"]) < 1 for r in rows)
    if mode == "post2":
        assert all(abs(r["dir_dot_delta"]) < 1e-6 for r in rows)


def test_data_seed(tmp_path):
    from sl_pilot import numbers

    def raw(sub, **kw):
        cfg = Config(model_id="tiny-random", n_raw=30, teacher_backend="dummy", output_dir=str(tmp_path / sub), **kw)
        return numbers.generate(cfg).read_text()
    a, b, a2, d = raw("a", data_seed=1), raw("b", data_seed=2), raw("c", data_seed=1), raw("d")
    assert a == a2 and a != b and d == raw("e", seeds=[0]) and d != a  # None -> seeds[0]


def test_run_info(tmp_path):
    cfg = with_(make_cfg(tmp_path, "pre2"), max_steps=1)
    info = json.loads((train(cfg, 0) / "run_info.json").read_text())
    assert info["config"]["projection"] == "pre2" and isinstance(info["gpu"], str)
    assert info["git_commit"] is None or len(info["git_commit"]) == 40
    assert {"torch", "transformers", "seed"} <= set(info)
