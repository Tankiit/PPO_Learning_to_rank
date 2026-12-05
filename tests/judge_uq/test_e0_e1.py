import json
import subprocess
import sys
import numpy as np
import pytest
from src.judge_uq import chaosnli, synthetic
from src.judge_uq.data import chaos_votes


def _write_mock_chaosnli(path, include_alphanli=False):
    rows = []
    for i in range(12):
        premise = f"Premise group {i // 2}"
        if include_alphanli:
            rows.append({
                "uid": f"alpha-{i}",
                "label_counter": {"1": 70 if i % 2 == 0 else 50, "2": 30 if i % 2 == 0 else 50},
                "example": {
                    "obs1": premise,
                    "obs2": "Observation two.",
                    "hyp1": f"Hyp1 {i}",
                    "hyp2": f"Hyp2 {i}",
                },
            })
        else:
            rows.append({
                "uid": f"nli-{i}",
                "label_counter": {"e": 96, "n": 3, "c": 1} if i % 2 == 0 else {"e": 34, "n": 33, "c": 33},
                "example": {"premise": premise, "hypothesis": f"Hyp {i}"},
            })
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_chaos_votes_supports_nli_and_alphanli(tmp_path):
    nli_path = tmp_path / "nli.jsonl"
    alpha_path = tmp_path / "alpha.jsonl"
    _write_mock_chaosnli(nli_path, include_alphanli=False)
    _write_mock_chaosnli(alpha_path, include_alphanli=True)

    nli_items = list(chaos_votes(nli_path))
    alpha_items = list(chaos_votes(alpha_path))
    assert nli_items[0]["labels"] == ["e", "n", "c"]
    assert sum(nli_items[0]["counts"]) == 100
    assert alpha_items[0]["labels"] == ["1", "2"]
    assert sum(alpha_items[0]["counts"]) == 100


def test_e1_nested_counts_and_disjoint_splits(tmp_path):
    nli_path = tmp_path / "nli.jsonl"
    _write_mock_chaosnli(nli_path, include_alphanli=False)

    rows = chaosnli.run(nli_path, seed=7, budgets=(0, 4, 16), tune_prior=True)
    assert len(rows) == 12 * 3

    split_groups = {}
    for r in rows:
        assert sum(r["obs_counts"]) == r["n"]
        assert sum(r["obs_counts"]) + sum(r["heldout_counts"]) == r["n_total"]
        assert r["total"] == pytest.approx(r["au"] + r["eu"])
        split_groups.setdefault(r["split"], set()).add(r["group_key"])

    splits = list(split_groups.values())
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            assert not (a & b)

    summary = chaosnli.summarize(rows)
    assert any(s["split"] == "test" and s["n"] == 16 for s in summary)


def test_e0_real_strata(tmp_path):
    nli_path = tmp_path / "nli.jsonl"
    _write_mock_chaosnli(nli_path, include_alphanli=False)
    rows = chaosnli.run_e0(nli_path, seed=42, budgets=(0, 32))
    summary = chaosnli.summarize_e0(rows)
    by_key = {(s["stratum"], s["n"]): s for s in summary}
    assert by_key[("low_disagreement", 0)]["total"] == pytest.approx(by_key[("high_disagreement", 0)]["total"])
    assert by_key[("low_disagreement", 32)]["au"] < by_key[("high_disagreement", 32)]["au"]
    assert by_key[("high_disagreement", 32)]["eu"] < by_key[("high_disagreement", 0)]["eu"]


def test_cli_runs_e0_and_e1(tmp_path):
    nli_path = tmp_path / "nli.jsonl"
    _write_mock_chaosnli(nli_path, include_alphanli=False)

    e0_out = tmp_path / "e0.jsonl"
    e1_out = tmp_path / "e1.jsonl"
    subprocess.run(
        [
            sys.executable, "-m", "src.judge_uq.cli",
            "--experiment", "e0",
            "--data-path", str(nli_path),
            "--output", str(e0_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, "-m", "src.judge_uq.cli",
            "--experiment", "e1",
            "--data-path", str(nli_path),
            "--output", str(e1_out),
        ],
        check=True,
    )
    assert e0_out.exists() and len(e0_out.read_text().splitlines()) == 12 * 5
    assert e1_out.exists() and len(e1_out.read_text().splitlines()) == 12 * 4
