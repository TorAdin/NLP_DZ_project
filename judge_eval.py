import argparse
import json
import runpy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from train import STARTER, evaluate_scores, load_public, threshold


SYSTEM = "Classify the authorship of the web excerpt using only writing style. Answer A for human and B for language model."


def sample(frame, size):
    if size >= len(frame):
        return frame
    _, sample_frame = train_test_split(frame, test_size=size, random_state=42,
                                       stratify=frame.lang + "_" + frame.label.astype(str))
    return sample_frame.sort_index()


def classify(endpoint, item):
    text = item.text[:480].replace("<|", "< |")
    prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    payload = {"prompt": prompt, "n_predict": 1, "n_probs": 2, "post_sampling_probs": True,
               "temperature": 1, "top_k": 0, "top_p": 1, "min_p": 0,
               "grammar": 'root ::= "A" | "B"', "seed": 42, "cache_prompt": True}
    response = requests.post(endpoint + "/completion", json=payload, timeout=90)
    response.raise_for_status()
    result = response.json()
    probabilities = {x["token"]: x["prob"] for x in result["completion_probabilities"][0]["top_probs"]}
    if set(probabilities) != {"A", "B"}:
        raise ValueError(f"Invalid constrained probabilities: {probabilities}")
    score = float(np.log(max(probabilities["B"], 1e-12)) - np.log(max(probabilities["A"], 1e-12)))
    return {"id": item.id, "score": score}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:17891")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--public", type=Path, default=STARTER / "public.parquet")
    ap.add_argument("--dev", type=int, default=110)
    ap.add_argument("--test", type=int, default=240)
    ap.add_argument("--test-prefix", type=int, default=140)
    ap.add_argument("--from-cache", action="store_true")
    args = ap.parse_args()
    frame = load_public(args.public)
    dev = sample(frame[frame.fold.eq(1)], args.dev)
    test = sample(frame[frame.fold.eq(0)], args.test).head(args.test_prefix)
    merged = pd.concat([dev, test])
    args.out.mkdir(exist_ok=True, parents=True)
    cache = args.out / "judge_cache.jsonl"
    rows = {r["id"]: r["score"] for r in map(json.loads, cache.read_text(encoding="utf-8").splitlines())} if cache.exists() else {}
    start = time.monotonic()
    todo = merged.loc[~merged.id.isin(rows)]
    if args.from_cache and len(todo):
        raise ValueError(f"Missing {len(todo)} scores for the fixed comparison.")
    if len(todo):
        with cache.open("a", encoding="utf-8") as file, ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(lambda row: classify(args.server, row), todo.itertuples()):
                rows[result["id"]] = result["score"]
                file.write(json.dumps(result) + "\n")
                file.flush()
                if len(rows) % 25 == 0:
                    print(f"judge {len(rows)}/{len(merged)}, {time.monotonic()-start:.1f} s", flush=True)
    dev_scores, test_scores = (part.id.map(rows).to_numpy() for part in (dev, test))
    cut = threshold(dev.label, dev_scores)
    ev = runpy.run_path(str(STARTER / "evaluate.py"))["evaluate"]
    metrics = evaluate_scores(ev, test, test_scores, cut, 1000)
    pd.DataFrame({"id": test.id, "score": test_scores, "pred": (test_scores>=cut).astype(int)}).to_csv(args.out/"heldout_judge.csv", index=False)
    (args.out/"judge_metrics.json").write_text(json.dumps({"threshold": cut, "dev_size": len(dev), "metrics": metrics}, indent=2)+"\n", encoding="utf-8")
    print("judge", {k: metrics[k] for k in ("pr_auc", "f1", "tpr_at_fpr_1pct")}, flush=True)


if __name__ == "__main__":
    main()
