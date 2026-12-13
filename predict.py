import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from detector import score_texts


def batches(path, size=128):
    ids, texts, seen = [], [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_num, line in enumerate(stream, 1):
            item = json.loads(line)
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("text"), str):
                raise ValueError(f"Line {line_num}: expected string fields id and text")
            key = item["id"]
            if key in seen:
                raise ValueError(f"Line {line_num}: duplicate id")
            seen.add(key)
            ids.append(key)
            texts.append(item["text"])
            if len(ids) == size:
                yield ids, texts
                ids, texts = [], []
    if ids:
        yield ids, texts


def predict(model, source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must be different files")
    bundle = joblib.load(model)
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent,
                                prefix=output.name + ".", suffix=".tmp", delete=False) as stream:
            pending = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(("id", "score", "pred"))
            for ids, texts in batches(source):
                scores = score_texts(bundle, texts)
                for key, score in zip(ids, scores, strict=True):
                    if not math.isfinite(score):
                        raise ValueError(f"Non-finite score for {key}")
                    writer.writerow((key, f"{score:.8f}", int(score >= bundle["threshold"])))
        pending.replace(output)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path(__file__).parent / "artifacts" / "detector.joblib")
    args = ap.parse_args()
    predict(args.model, args.input, args.output)


if __name__ == "__main__":
    main()
