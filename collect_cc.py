import argparse
import gzip
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit

import requests


ROOT = "https://data.commoncrawl.org/"
DUMPS = ("2018-51", "2019-51", "2020-50", "2021-49", "2022-49", "2023-50", "2024-51", "2025-51", "2026-47")
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
LATIN = re.compile(r"[a-z]", re.IGNORECASE)
EN_WORDS = frozenset("the is are be a an from with that this those these into and not was were to with by for of".split())
RU_WORDS = frozenset("и в на за как это из о не от для с по будет что при или его также можно".split())
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def get(url, stream=False):
    response = requests.get(url, timeout=(15, 55), stream=stream)
    response.raise_for_status()
    return response


def records(file):
    while True:
        line = file.readline()
        if not line:
            break
        if not line.startswith(b"WARC/"):
            continue
        headers = {}
        while raw := file.readline():
            if not raw.strip():
                break
            key, sep, value = raw.partition(b":")
            if sep:
                headers[key.decode("ascii", errors="ignore").lower()] = value.strip().decode("utf-8", errors="replace")
        if "content-length" not in headers:
            raise ValueError("Missing WET record content length")
        size = int(headers["content-length"])
        body = file.read(size)
        if len(body) != size:
            raise ValueError("Truncated WET record")
        if headers.get("warc-type") == "conversion":
            yield headers, body


def language(text):
    sample = text[:5000].casefold()
    words = WORD.findall(sample)
    if len(words) < 20:
        return None
    cyr, lat = len(CYRILLIC.findall(sample)), len(LATIN.findall(sample))
    if cyr > 4 * lat and sum(word in RU_WORDS for word in words) >= max(3, len(words) // 25):
        return "ru"
    if lat > 10 * cyr and sum(word in EN_WORDS for word in words) >= max(4, len(words) // 12):
        return "en"
    return None


def collect_year(dump, count, limit, files):
    dump_id = f"CC-MAIN-{dump}"
    with get(ROOT + f"crawl-data/{dump_id}/wet.paths.gz") as res:
        paths = gzip.decompress(res.content).decode("ascii").splitlines()
    rng = random.Random(42 + int(dump[:4]))
    sample = {"en": [], "ru": []}
    totals = {"en": 0, "ru": 0}
    used = set()
    completed = 0
    for path in rng.sample(paths, files + 4):
        try:
            response = get(ROOT + path, stream=True)
        except requests.RequestException as error:
            print(dump_id, "skipping unavailable file", type(error).__name__, path, flush=True)
            continue
        with response, gzip.GzipFile(fileobj=response.raw) as file:
            for headers, body in islice(records(file), limit):
                text = body.decode("utf-8", errors="replace").strip()
                lang = language(text)
                url = headers.get("warc-target-uri", "")
                if not lang:
                    continue
                try:
                    host = (urlsplit(url).hostname or "").removeprefix("www.")
                except ValueError:
                    continue
                if not host:
                    continue
                key = hashlib.sha256(text.encode()).hexdigest()
                if key in used:
                    continue
                used.add(key)
                totals[lang] += 1
                row = {"id": key, "year": int(dump[:4]), "lang": lang, "domain": host,
                       "text": text, "url": url, "crawl": dump_id, "file": path,
                       "crawl_date": headers.get("warc-date", "")}
                if len(sample[lang]) < count:
                    sample[lang].append(row)
                else:
                    index = rng.randrange(totals[lang])
                    if index < count:
                        sample[lang][index] = row
        completed += 1
        if completed == files:
            break
    if not all(sample.values()):
        raise ValueError(f"{dump_id}: did not collect both languages: {totals}")
    print(dump_id, {k: len(v) for k, v in sample.items()}, flush=True)
    return [row for rows in sample.values() for row in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--per-lang", type=int, default=120)
    ap.add_argument("--records-per-file", type=int, default=4500)
    ap.add_argument("--files", type=int, default=1)
    ap.add_argument("--dumps", nargs="+", default=DUMPS)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def save(dump):
        path = args.output / f"CC-MAIN-{dump}.jsonl"
        if path.exists():
            print(dump, "cached", flush=True)
            return
        rows = collect_year(dump, args.per_lang, args.records_per_file, args.files)
        pending = path.with_suffix(".tmp")
        with pending.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save, args.dumps))


if __name__ == "__main__":
    main()
