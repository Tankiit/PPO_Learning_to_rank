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
        if "premise" in example:
            labels = ["e", "n", "c"]
            yield {
                "qid": str(row.get("uid", example.get("pairID", example["premise"]))),
                "group_key": example["premise"],
                "premise": example["premise"],
                "hypothesis": example["hypothesis"],
                "labels": labels,
                "counts": [counts.get(k, 0) for k in labels],
            }
        else:
            labels = ["1", "2"]
            group_key = f"{example['obs1']} || {example['obs2']}"
            yield {
                "qid": str(row.get("uid", group_key)),
                "group_key": group_key,
                "obs1": example["obs1"],
                "obs2": example["obs2"],
                "hyp1": example["hyp1"],
                "hyp2": example["hyp2"],
                "labels": labels,
                "counts": [counts.get(k, 0) for k in labels],
            }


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
