import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from detector import score_texts
from train import STARTER, load_public


def rows_from(directory):
    for path in sorted(directory.glob("CC-MAIN-*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def predict(frame, model):
    scores = np.concatenate([score_texts(model, frame.text.iloc[offset:offset+128].tolist())
                             for offset in range(0, len(frame), 128)])
    return scores >= model["threshold"]


def estimate(frame, calibration, rng, n_boot):
    docs = len(frame)
    count = int(frame.pred.sum())
    raw = count / docs
    human = calibration[calibration.label.eq(0)]
    machine = calibration[calibration.label.eq(1)]
    fpr, tpr = float(human.pred.mean()), float(machine.pred.mean())
    if not tpr > fpr:
        raise ValueError(f"Calibration is not identifiable (FPR={fpr}, TPR={tpr}).")
    p = float(np.clip((raw-fpr)/(tpr-fpr), 0, 1))
    draws = [rng.binomial(size, (hit+.5)/(size+1), n_boot)/size for hit,size in
             ((count,docs), (int(human.pred.sum()),len(human)), (int(machine.pred.sum()),len(machine)))]
    q, f, t = draws
    defined = t > f
    corrected = np.clip((q[defined]-f[defined])/(t[defined]-f[defined]), 0, 1)
    low, high = map(float,np.quantile(corrected,[.025,.975]))
    return docs, raw, p, low, high


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--public", type=Path, default=STARTER / "public.parquet")
    args = ap.parse_args()
    web = pd.DataFrame(rows_from(args.data)).drop_duplicates(["year", "id"])
    calibration = load_public(args.public)
    calibration = calibration.loc[calibration.fold.eq(0)].copy()
    model = joblib.load(args.model)
    web["pred"] = predict(web, model)
    calibration["pred"] = predict(calibration, model)
    top = set(web.domain.value_counts().head(20).index)
    rng = np.random.default_rng(42)
    final = []
    for (year, lang), part in web.groupby(["year", "lang"]):
        cal = calibration.loc[calibration.lang.eq(lang)]
        final.append((year, lang, "all", *estimate(part, cal, rng, 4000)))
        for domain, group in part[part.domain.isin(top)].groupby("domain"):
            final.append((year, lang, domain, *estimate(group, cal, rng, 4000)))
    result = pd.DataFrame(final, columns=["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"])
    result.to_csv(args.output, index=False, float_format="%.6f")
    sensitivity = []
    for (year, lang), part in web.groupby(["year", "lang"]):
        historical = web[web.year.le(2020) & web.lang.eq(lang)].assign(label=0)
        positives = calibration[calibration.lang.eq(lang) & calibration.label.eq(1)]
        cal = pd.concat([historical[["label", "pred"]], positives[["label", "pred"]]])
        sensitivity.append((year, lang, "all", *estimate(part, cal, rng, 4000)))
    pd.DataFrame(sensitivity, columns=result.columns).to_csv(args.output.with_name("cc_share_sensitivity.csv"),
                                                              index=False, float_format="%.6f")
    web[["id", "year", "lang", "domain", "pred"]].to_csv(args.output.with_name("cc_scores.csv"), index=False)
    info = {"docs": int(len(web)), "domains": sorted(top),
            "wet_files": {str(year): sorted(group.file.unique()) for year,group in web.groupby("year")}, "calibration": {
        lang: {"fpr": float(group[group.label.eq(0)].pred.mean()), "tpr": float(group[group.label.eq(1)].pred.mean())}
        for lang, group in calibration.groupby("lang") if lang in {"en", "ru"}},
    }
    args.output.with_name("cc_metadata.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(result.loc[result.domain.eq("all")].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
