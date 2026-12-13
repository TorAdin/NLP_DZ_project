import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import requests


M4 = "https://raw.githubusercontent.com/mbzuai-nlp/M4/main/data/"
RU = "https://raw.githubusercontent.com/CoffeBank/Ru-hard-detection-dataset/main/main/news/"
FILES = {
    **{name: M4+name for name in ("arxiv_chatGPT.jsonl", "reddit_cohere.jsonl", "reddit_dolly.jsonl",
                                 "russian_chatGPT.jsonl", "russian_davinci.jsonl")},
    "ru_human.json": RU+"original_news.json",
    "ru_gen.json": RU+"generated_news.json",
    "ru_para.json": RU+"paraphrased_news.json",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--m4-per-file", type=int, default=800)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)

    def fetch(item):
        name, url = item
        path = args.output / name
        if path.exists():
            return
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            if name.endswith(".jsonl"):
                lines = islice((line for line in response.iter_lines(chunk_size=8192) if line), args.m4_per_file)
                text = "\n".join(json.dumps(json.loads(line), ensure_ascii=False) for line in lines)+"\n"
            else:
                text = json.dumps(response.json(), ensure_ascii=False)
        pending = path.with_suffix(".tmp")
        pending.write_text(text, encoding="utf-8")
        pending.replace(path)
        print(name, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, FILES.items()))


if __name__ == "__main__":
    main()
