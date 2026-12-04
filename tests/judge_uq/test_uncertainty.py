import numpy as np
import pytest
from src.judge_uq.uncertainty import posterior, ensemble_disagreement
from src.judge_uq.synthetic import run
from src.judge_uq.data import split_indices


def test_equal_mean_different_concentration():
    a, b = posterior([0, 0]), posterior([100, 100])
    assert a["total"] == pytest.approx(b["total"])
    assert a["eu"] > b["eu"]
    assert a["au"] < b["au"]


def test_identity_and_agreement():
    for a in (posterior([3, 5]), posterior([0, 0, 0])):
        assert a["total"] == pytest.approx(a["au"] + a["eu"])
    assert ensemble_disagreement([[.5, .5], [.5, .5]])["between"] == pytest.approx(0)


def test_invalid_counts():
    with pytest.raises(ValueError):
        posterior([-1, 2])


def test_synthetic():
    rows = run(repetitions=4)
    assert len(rows) == 32
    assert all(r["true_au"] == pytest.approx(np.log(2) if r["world"] == "ambiguous" else 0) for r in rows)


def test_group_splits():
    groups = np.repeat(np.arange(20), 2)
    s = split_indices(groups)
    sets = [set(groups[i]) for i in s.values()]
    assert not any(a & b for i, a in enumerate(sets) for b in sets[i+1:])
    assert sum(map(len, sets)) == 20
