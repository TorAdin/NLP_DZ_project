import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--sample", type=int)
    args = ap.parse_args()
    text = pd.read_parquet(args.public, columns=["id", "text"])
    if args.sample is not None:
        text = text.sample(n=args.sample, random_state=42)
    text.to_json(args.output, orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    main()
