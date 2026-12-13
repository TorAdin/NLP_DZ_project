import argparse
import json
import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from train import STARTER, evaluate_scores, load_public, threshold


def encode(texts, model_path):
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()
    torch.backends.quantized.engine = "fbgemm"
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    vectors = []
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(texts), 32):
            batch = tokenizer(["passage: " + text[:1600] for text in texts[offset:offset+32]],
                              padding=True, truncation=True, max_length=96, return_tensors="pt")
            h = model(**batch).last_hidden_state
            m = batch.attention_mask.unsqueeze(-1)
            vectors.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy())
            if offset % 512 == 0:
                print(f"{offset + len(h)}/{len(texts)} embeddings, {time.monotonic()-start:.1f} s", flush=True)
    return np.concatenate(vectors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--public", type=Path, default=STARTER / "public.parquet")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frame = load_public(args.public)
    file = args.out / "e5_small_int8.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as cache:
            if not np.array_equal(cache["ids"], frame.id.to_numpy(dtype=str)):
                raise ValueError("Embedding cache refers to a different dataset")
            vectors = cache["vectors"]
    else:
        vectors = encode(frame.text.tolist(), args.model)
        np.savez(file, ids=frame.id.to_numpy(dtype=str), vectors=vectors)
    train, dev, test = frame.fold.ge(2), frame.fold.eq(1), frame.fold.eq(0)
    lr = LogisticRegression(C=4, max_iter=500, class_weight="balanced", random_state=42)
    lr.fit(vectors[train], frame.label[train])
    s = lr.decision_function(vectors)
    cut = threshold(frame.label[dev], s[dev])
    ei = runpy.run_path(str(STARTER / "evaluate.py"))["evaluate"]
    metrics = evaluate_scores(ei, frame[test], s[test], cut, 1000)
    pd.DataFrame({"id": frame.id[test], "score": s[test], "pred": (s[test]>=cut).astype(int)}).to_csv(args.out/"heldout_e5.csv", index=False)
    (args.out/"embedding_metrics.json").write_text(json.dumps({"threshold": cut, "metrics": metrics}, indent=2)+"\n", encoding="utf-8")
    print("E5", {key: metrics[key] for key in ("pr_auc", "f1", "tpr_at_fpr_1pct")}, flush=True)


if __name__ == "__main__":
    main()
