import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


def key(text):
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().casefold()).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    pairs, taken = [], set()

    def add_pair(human, generated, model, lang, domain, method, source, prompt=None, variant=None):
        human, generated = human.strip(), generated.strip()
        group = key(human)
        pair_key = (group, key(generated), model)
        if min(len(human), len(generated)) < 100 or group == key(generated) or pair_key in taken:
            return
        taken.add(pair_key)
        fold = int(group[:12], 16) % 10
        pairs.append({"group_id": group, "human_text": human, "generated_text": generated, "generator": model,
                      "lang": lang, "domain": domain, "generation_type": method,
                      "source": source, "prompt": prompt, "variant": variant,
                      "split": "test" if fold == 0 else "dev" if fold == 1 else "train"})

    for path in sorted(args.raw.glob("*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if path.name.startswith("russian"):
                    lang, domain, mode = "ru", "ruatd", "rewrite"
                elif path.name.startswith("arxiv"):
                    lang, domain, mode = "en", "arxiv", "abstract_from_title"
                else:
                    lang, domain, mode = "en", "reddit_qa", "answer_from_question"
                add_pair(row["human_text"], row["machine_text"], row["model"], lang, domain,
                         mode, f"mbzuai-nlp/M4:{path.name}", row.get("prompt"))

    def load(name):
        return {row["id"]: row for row in json.loads((args.raw / name).read_text(encoding="utf-8"))}

    humans, generated, paraphrased = load("ru_human.json"), load("ru_gen.json"), load("ru_para.json")
    for identifier, original in humans.items():
        for collection, mode in ((generated, "generation_from_summary"), (paraphrased, "upstream_ai_rewrite")):
            other = collection[identifier]
            if other["id"] != identifier or other["dataset"] != original["dataset"]:
                raise ValueError(f"Mismatched Russian news pair {identifier}")
            add_pair(original["text"], other["text"], other["model"], "ru", "lenta_news",
                     mode, "CoffeBank/Ru-hard-detection-dataset:main/news", variant=other.get("paraphrasing_type"))
    frame = pd.DataFrame(pairs)
    assert frame.groupby("group_id").split.nunique().max() == 1
    args.output.parent.mkdir(exist_ok=True, parents=True)
    frame.to_parquet(args.output, index=False)
    print(frame.groupby(["lang", "generation_type", "split"]).size().to_string())
    print(len(frame), "pairs;", frame.group_id.nunique(), "human sources;", frame.generator.nunique(), "generators")


if __name__ == "__main__":
    main()
