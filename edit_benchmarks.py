import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import requests

from detector import score_texts


API = "https://datasets-server.huggingface.co/filter"
SLOP = {"dataset": "VoightKampffLabs/slop-detect-dataset-v6", "config": "default", "split": "validation"}
RAID = {"dataset": "liamdugan/raid", "config": "raid", "split": "train"}


def rows(dataset, where, n):
    for attempt in range(3):
        response = requests.get(API, params=dataset | {"where": where, "length": n, "offset": 0}, timeout=(15, 45))
        if response.status_code not in {429, 502, 503, 504}:
            break
        if attempt < 2:
            time.sleep(2**attempt)
    response.raise_for_status()
    return [result["row"] for result in response.json()["rows"]]


def condition(field, keys):
    quoted = ["'"+key.replace("'", "''")+"'" for key in sorted(keys)]
    return " OR ".join(f'"{field}"={key}' for key in quoted)


def get_pairs(kind):
    if kind == "human_edits":
        edited = rows(SLOP, '"kind"=2 AND "target"<0.15', 42)[:24]
        keys = {x["doc_id"] for x in edited}
        original = {x["doc_id"]: x for x in rows(SLOP, '"kind"=0 AND ('+condition("doc_id", keys)+')', 42)}
        return [{"human": original[x["doc_id"]], "edited": x} for x in edited if x["doc_id"] in original]

    rewritten = rows(RAID, '"attack"=\'paraphrase\' AND "model"<>\'human\'', 24)
    field = next(k for k in ("adv_source_id", "source_id", "original_id") if k in rewritten[0])
    keys = sorted({x[field] for x in rewritten if x[field]})
    batches = [keys[offset:offset+4] for offset in range(0,len(keys),4)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        retrieved = list(pool.map(lambda block: rows(RAID,condition("id",block),len(block)),batches))
    original = {x["id"]: x for block in retrieved for x in block}
    return [{"original": original[x[field]], "paraphrase": x} for x in rewritten if x[field] in original]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--artifacts", required=True, type=Path)
    args = ap.parse_args()
    args.raw.mkdir(exist_ok=True, parents=True)
    model = joblib.load(args.artifacts / "detector.joblib")
    comparisons = {}
    for kind, before_key, after_key in (("human_edits", "human", "edited"), ("raid_paraphrase", "original", "paraphrase")):
        raw = args.raw / ("raid_llm_paraphrase.json" if kind == "raid_paraphrase" else f"{kind}.json")
        if raw.exists():
            pairs = json.loads(raw.read_text(encoding="utf-8"))
        else:
            pairs = get_pairs(kind)
            raw.write_text(json.dumps(pairs, ensure_ascii=False)+"\n", encoding="utf-8")
        if not pairs:
            raise ValueError(f"No pairs for {kind}")
        if kind == "raid_paraphrase" and any(pair[before_key]["model"] == "human" for pair in pairs):
            raise ValueError("An LLM paraphrase had a human parent")
        key = "text" if "text" in pairs[0][before_key] else "generation"
        left, right = ([p[variant][key] for p in pairs] for variant in (before_key, after_key))
        a, b = score_texts(model,left), score_texts(model,right)
        cutoff = model["threshold"]
        comparisons[kind] = {"pairs": len(pairs), "flag_before": float(np.mean(a>=cutoff)),
                             "flag_after": float(np.mean(b>=cutoff)), "mean_score_change": float(np.mean(b-a))}
        print(kind, comparisons[kind], flush=True)
    (args.artifacts/"edit_metrics.json").write_text(json.dumps(comparisons,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
