"""CPU-only E0 and E1 real-data ChaosNLI runners; no model downloads or API calls."""
import argparse
import json
from pathlib import Path
from . import chaosnli

DEFAULT_CHAOSNLI_CANDIDATES = (
    Path("data/chaosNLI_v1.0/chaosNLI_mnli_m.jsonl"),
    Path("../data/chaosNLI_v1.0/chaosNLI_mnli_m.jsonl"),
)


def _resolve_chaosnli_path(data_path):
    if data_path is not None:
        return Path(data_path)
    for candidate in DEFAULT_CHAOSNLI_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "ChaosNLI file not found; pass --data-path explicitly "
        "(e.g. ../data/chaosNLI_v1.0/chaosNLI_mnli_m.jsonl)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("e0", "e1"), default="e0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--prior", type=float, default=1.0)
    parser.add_argument("--tune-prior", action="store_true")
    args = parser.parse_args()

    data_path = _resolve_chaosnli_path(args.data_path)
    if args.experiment == "e0":
        budgets = tuple(args.budgets) if args.budgets is not None else (0, 4, 16, 32, 64)
        rows = chaosnli.run_e0(
            data_path=data_path,
            seed=args.seed,
            budgets=budgets,
            prior=args.prior,
        )
        summary = chaosnli.summarize_e0(rows)
    else:
        budgets = tuple(args.budgets) if args.budgets is not None else (0, 4, 16, 32)
        rows = chaosnli.run(
            data_path=data_path,
            seed=args.seed,
            budgets=budgets,
            prior=args.prior,
            tune_prior=args.tune_prior,
        )
        summary = chaosnli.summarize(rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if args.summary_output is not None:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
