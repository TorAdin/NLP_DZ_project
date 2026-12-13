import argparse
import json
import re
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from detector import MARKUP, LAYOUT, score_texts, style_features, style_model
from train import STARTER, evaluate_scores, load_public, threshold


def metrics(y, s, cutoff):
    fpr, tpr, _ = roc_curve(y, s)
    return {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "tpr_at_fpr_1pct": float(tpr[fpr <= .01].max()), "f1": float(f1_score(y, s >= cutoff))}


def score_batch(model, texts):
    return np.concatenate([score_texts(model, texts[start:start+128]) for start in range(0, len(texts), 128)])


def format_clean(s):
    return re.sub(r"\s+", " ", MARKUP.sub("", LAYOUT.sub("", s))).strip()


def out_of_domain(pairs, model):
    scores = {}
    for (domain, subtype), group in pairs[pairs.split.eq("test")].groupby(["domain", "generation_type"]):
        x = []
        x_clean = []
        for row in group.itertuples():
            x.extend((row.human_text, row.generated_text))
            hs, ms = format_clean(row.human_text), format_clean(row.generated_text)
            size = min(len(hs), len(ms), 1000)
            x_clean.extend((hs[:size], ms[:size]))
        y = np.tile([0, 1], len(group))
        cutoff = model["threshold"]
        scores[domain+"/"+subtype] = {"pairs": len(group),
                                     "raw": metrics(y, score_batch(model, x), cutoff),
                                     "matched_length_no_markup": metrics(y, score_batch(model, x_clean), cutoff)}
    return scores


def logo(frame, embeddings):
    features = style_features(frame.text)
    folds = frame.fold.to_numpy()
    labels = frame.label.to_numpy()
    generators = frame.generator.to_numpy()
    scores = {}
    for generator in sorted(set(generators) - {"human"}):
        keep = generators != generator
        tr, dv = (folds >= 2) & keep, (folds == 1) & keep
        te = (folds == 0) & (~keep | (labels == 0))
        if not labels[te].any():
            continue
        cb = style_model().fit(features[tr], labels[tr])
        lr = LogisticRegression(C=4, max_iter=500, class_weight="balanced", random_state=42).fit(embeddings[tr], labels[tr])
        cb_dev, cb_test = [cb.predict(features[m], prediction_type="RawFormulaVal") for m in (dv, te)]
        e_dev, e_test = [lr.decision_function(embeddings[m]) for m in (dv, te)]
        scores[generator] = {"n_machine": int(labels[te].sum()), "n_human": int((labels[te]==0).sum()),
                             "style": metrics(labels[te], cb_test, threshold(labels[dv], cb_dev)),
                             "e5": metrics(labels[te], e_test, threshold(labels[dv], e_dev))}
        print("LOGO", generator, scores[generator]["n_machine"], flush=True)
    return scores


def comparable(frame, directory):
    methods = ("text_tfidf", "style_catboost", "blend", "e5", "judge")
    files = {m: pd.read_csv(directory / f"heldout_{m}.csv", dtype={"id": str}) for m in methods}
    ids = set(files["judge"].id)
    ev = runpy.run_path(str(STARTER / "evaluate.py"))["evaluate"]
    compare = {m: ev(frame.loc[frame.id.isin(ids)], pred.loc[pred.id.isin(ids)], n_boot=0)
               for m, pred in files.items()}
    return compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--public", type=Path, default=STARTER / "public.parquet")
    ap.add_argument("--stage", choices=("main", "compare"), default="main")
    args = ap.parse_args()
    out = args.artifacts
    frame = load_public(args.public)
    if args.stage == "compare":
        (out/"method_comparison.json").write_text(json.dumps(comparable(frame,out),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        return
    model = joblib.load(out / "detector.joblib")
    pairs = pd.read_parquet(out / "pairs.parquet")
    outside = out_of_domain(pairs, model)
    code = frame[frame.fold.eq(0) & frame.text.str.contains(r"```|</?(?:code|pre)\b|(?m:^\s*(?:def |import |#include ))", regex=True)].copy()
    if not code.empty:
        code_scores = score_batch(model, code.text.tolist())
        outside["public_code_markers"] = {"docs": len(code), "n_llm": int(code.label.sum()),
                                          "flag_share": float(np.mean(code_scores>=model["threshold"]))}
        if code.label.nunique() == 2:
            outside["public_code_markers"]["metrics"] = metrics(code.label,code_scores,model["threshold"])
    (out/"domain_metrics.json").write_text(json.dumps(outside,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Pair domains", list(outside), flush=True)
    with np.load(out / "e5_small_int8.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["ids"], frame.id.to_numpy(dtype=str)):
            raise ValueError("Embedding cache and public dataset IDs differ")
        by_generator = logo(frame, archive["vectors"])
    (out/"logo.json").write_text(json.dumps(by_generator,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
