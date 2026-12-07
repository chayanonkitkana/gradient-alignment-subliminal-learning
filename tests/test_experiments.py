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
