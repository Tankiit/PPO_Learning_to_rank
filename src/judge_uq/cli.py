"""CPU-only synthetic pilot; no model downloads or API calls."""
import argparse
import json
from pathlib import Path
from .synthetic import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in run(seed=args.seed)))


if __name__ == "__main__":
    main()
