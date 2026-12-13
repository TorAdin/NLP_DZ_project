import argparse
import json
import runpy
import time
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from detector import excerpts, style_features, style_model, text_model


HERE = Path(__file__).resolve().parent
STARTER = HERE.parent if (HERE.parent / "evaluate.py").exists() else HERE
SEED = 42


def load_public(path):
    frame = pd.read_parquet(path)
    frame["group_id"] = frame.url.map(lambda url: (urlsplit(url).hostname or "").removeprefix("www."))
    strata = frame.label.astype(str) + "_" + frame.lang
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, rows) in enumerate(split.split(frame, strata, frame.group_id)):
        frame.loc[rows, "fold"] = fold
    frame["fold"] = frame.fold.astype(int)
    return frame


def threshold(y, score):
    choices = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    return float(max(choices, key=lambda val: f1_score(y, score >= val, zero_division=0)))


def evaluate_scores(evaluate, test, scores, cut, bootstrap=0):
    preds = pd.DataFrame({"id": test.id, "score": scores, "pred": (scores >= cut).astype(int)})
    return evaluate(test.drop(columns=["score", "pred"], errors="ignore"), preds, n_boot=bootstrap, seed=SEED)


def train(args):
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = load_public(args.public)
    ob = runpy.run_path(str(STARTER / "evaluate.py"))["evaluate"]
    y = frame.label.to_numpy()
    train_mask = frame.fold.ge(2).to_numpy()
    dev = frame.fold.eq(1).to_numpy()
    test = frame.fold.eq(0).to_numpy()
    snippets = frame.text.map(excerpts)
    engineered = style_features(frame.text)
    print("Features ready", round(time.monotonic() - start, 1), flush=True)
    lexical = text_model().fit(snippets[train_mask], y[train_mask])
    s_text = lexical.decision_function(snippets)
    print("Text model ready", round(time.monotonic() - start, 1), flush=True)
    structured = style_model().fit(engineered[train_mask], y[train_mask])
    s_style = structured.predict(engineered, prediction_type="RawFormulaVal")
    print("Style model ready", round(time.monotonic() - start, 1), flush=True)
    weight = float(max(np.linspace(0, 1, 11), key=lambda w: average_precision_score(y[dev], w*s_text[dev] + (1-w)*s_style[dev])))
    s_final = weight * s_text + (1-weight) * s_style
    all_scores = {"text_tfidf": s_text, "style_catboost": s_style, "blend": s_final}
    cutoffs = {name: threshold(y[dev], scores[dev]) for name, scores in all_scores.items()}
    grades = {}
    for name, scores in all_scores.items():
        grades[name] = evaluate_scores(ob, frame[test], scores[test], cutoffs[name], args.bootstrap)
        print(name, f"AP={grades[name]['pr_auc']:.4f}, F1={grades[name]['f1']:.4f}", flush=True)
    confounds = {}
    heldout = frame.loc[test].copy()
    heldout["score"] = s_final[test]
    for language in ("en", "ru"):
        d = heldout[heldout.lang.eq(language)]
        within = d[d.length.between(700, 3300)]
        for name, subset in ((language, d), (f"{language}_700_3300", within)):
            if subset.label.nunique() == 2:
                confounds[name] = {"documents": len(subset), "pr_auc": average_precision_score(subset.label, subset.score)}
    short = heldout[heldout.length.lt(1000)]
    grades["short_blend"] = evaluate_scores(ob, short, short.score, cutoffs["blend"])
    sample_errors = heldout.assign(pred=heldout.score.ge(cutoffs["blend"]).astype(int))
    sample_errors = sample_errors.loc[sample_errors.pred.ne(sample_errors.label), ["id", "lang", "generator", "label", "score", "text"]]
    sample_errors["text"] = sample_errors.text.str[:420]
    sample_errors.to_json(args.out / "errors.jsonl", lines=True, orient="records", force_ascii=False)
    joblib.dump({"text": lexical, "style": structured, "weight": weight, "threshold": cutoffs["blend"]},
                args.out / "detector.joblib", compress=3)
    frame[["id", "group_id", "fold"]].to_csv(args.out / "splits.csv", index=False)
    for name, scores in all_scores.items():
        predictions = pd.DataFrame({"id": frame.id[test], "score": scores[test], "pred": (scores[test] >= cutoffs[name]).astype(int)})
        predictions.to_csv(args.out / f"heldout_{name}.csv", index=False)
    summary = {"seed": SEED, "n": {k: int(m.sum()) for k, m in (("train", train_mask), ("dev", dev), ("test", test))},
               "text_weight": weight, "thresholds": cutoffs, "metrics": grades, "confounds": confounds}
    (args.out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", type=Path, default=STARTER / "public.parquet")
    ap.add_argument("--out", type=Path, default=HERE / "artifacts")
    ap.add_argument("--bootstrap", type=int, default=1000)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
