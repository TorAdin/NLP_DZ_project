import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from detector import style_features, style_model
from train import STARTER, evaluate_scores, load_public, threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True, type=Path)
    ap.add_argument("--public", type=Path, default=STARTER/"public.parquet")
    args = ap.parse_args()
    frame = load_public(args.public)
    pairs = pd.read_parquet(args.artifacts/"pairs.parquet")
    pairs = pairs.loc[pairs.split.eq("train")].drop_duplicates("group_id")
    pairs = pairs.groupby("lang", group_keys=False).sample(n=400, random_state=42)
    pool, design = [], []
    for row in pairs.itertuples():
        length = min(len(row.human_text), len(row.generated_text), 1600)
        pool.extend((row.human_text[:length], row.generated_text[:length]))
        design.extend((0, 1))
    original = style_features(frame.text)
    external = style_features(pool)
    train, dev, test = frame.fold.ge(2), frame.fold.eq(1), frame.fold.eq(0)
    model = style_model()
    model.fit(np.concatenate((original[train], external)), np.concatenate((frame.label[train], design)),
              sample_weight=np.concatenate((np.ones(int(train.sum())), np.full(len(design),.25))))
    scores = model.predict(original, prediction_type="RawFormulaVal")
    cut = threshold(frame.label[dev], scores[dev])
    ev = runpy.run_path(str(STARTER/"evaluate.py"))["evaluate"]
    result = evaluate_scores(ev, frame[test], scores[test], cut, 0)
    pd.DataFrame({"id":frame.id[test],"score":scores[test],"pred":(scores[test]>=cut).astype(int)}).to_csv(args.artifacts/"heldout_augmented_style.csv",index=False)
    (args.artifacts/"augmentation_metrics.json").write_text(json.dumps({"extra_pairs":len(pairs),"weight":.25,"threshold":cut,"metrics":result},indent=2)+"\n",encoding="utf-8")
    print("Pair-augmented style", {k:result[k] for k in ("pr_auc","f1","tpr_at_fpr_1pct")})


if __name__ == "__main__":
    main()
