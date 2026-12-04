"""Preserve original human votes; never derive votes from averaged scores."""
import json
from pathlib import Path
from itertools import combinations
from sklearn.model_selection import GroupShuffleSplit
from src.arr.schema import RankingGroup


def chaos_votes(path):
    """ChaosNLI categorical labels, not explanation preferences."""
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        counts = row["label_counter"]
        example = row["example"]
        yield {"qid": str(row.get("uid", example.get("pairID", example["premise"]))),
               "group_key": example["premise"],
               "premise": example["premise"], "hypothesis": example["hypothesis"],
               "labels": ["e", "n", "c"], "counts": [counts.get(k, 0) for k in ("e", "n", "c")]}


def candidate_pairs(group: RankingGroup):
    """No reference scores are passed into the judge prompt."""
    for a, b in combinations(sorted(group.candidates, key=lambda c: c.candidate_id), 2):
        yield {"qid": group.group_id, "question": group.question,
               "candidate_ids": [a.candidate_id, b.candidate_id],
               "a": a.text, "b": b.text, "data_fingerprint": group.data_fingerprint}


def split_indices(groups, seed=42):
    """Disjoint train/dev/test groups, approximately 60/20/20."""
    idx = list(range(len(groups)))
    train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed).split(idx, groups=groups))
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed).split(rest, groups=[groups[i] for i in rest]))
    return {"train": train, "dev": rest[dev], "test": rest[test]}
