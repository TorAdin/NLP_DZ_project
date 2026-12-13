import math
import re

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


MAX_CHARS = 10000
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE = re.compile(r"[.!?…]+(?:\s|$)")
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
LATIN = re.compile(r"[a-z]", re.IGNORECASE)
LAYOUT = re.compile(r"(?m)^\s*(?:[-*+]\s+|\d+[.)]\s+|#{1,6}\s+)")
MARKUP = re.compile(r"<[^<>]{1,250}>|\*\*|__|```")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
STOPS = (
    frozenset("the a and to of is in that for on you he she are as with it at by this from or was an be".split()),
    frozenset("и в на не что с по как для это за из о от или но к мы вы он они быть при".split()),
)


def excerpts(text):
    if len(text) <= MAX_CHARS:
        return text
    third = MAX_CHARS // 3
    middle = len(text) // 2
    return "\n".join((text[:third], text[middle:middle + third], text[-third:]))


def stats(values):
    return (float(np.mean(values)), float(np.std(values))) if values else (0.0, 0.0)


def style(text):
    s = excerpts(text)
    length = max(1, len(s))
    words = WORD.findall(s.casefold())
    count = max(1, len(words))
    sentences = [x.strip() for x in SENTENCE.split(s) if x.strip()]
    lines = [x.strip() for x in s.splitlines() if x.strip()]
    unique = len(set(words)) / count
    return [
        math.log1p(len(text)), math.log1p(len(words)), math.log1p(len(sentences)), math.log1p(len(lines)),
        unique, len(set(words[:150])) / max(1, len(words[:150])),
        len(set(zip(words, words[1:]))) / max(1, len(words) - 1),
        *stats([len(word) for word in words]),
        *stats([len(x.split()) for x in sentences]), *stats([len(x) for x in lines]),
        *[sum(word in vocab for word in words) / count for vocab in STOPS],
        len(CYRILLIC.findall(s)) / length, len(LATIN.findall(s)) / length,
        sum(c.isdigit() for c in s) / length, sum(c.isupper() for c in s) / length,
        sum(c.isspace() for c in s) / length, sum(ord(c) > 127 for c in s) / length,
        len(LAYOUT.findall(s)) / count, len(MARKUP.findall(s)) / count, len(URL.findall(s)) / count,
        *[s.count(ch) / length for ch in '\n.,;:!?-—–"«»()[]|@#$%'],
        sum(x[-1:] in ".!?" for x in lines) / max(1, len(lines)),
        len(set(lines)) / max(1, len(lines)),
    ]


def style_features(texts):
    return np.asarray([style(text) for text in texts], dtype=np.float32)


def text_model():
    return Pipeline([
        ("tfidf", FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                      max_features=160000, sublinear_tf=True, dtype=np.float32)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                      max_features=70000, sublinear_tf=True, dtype=np.float32)),
        ])),
        ("lr", LogisticRegression(C=4, solver="liblinear", class_weight="balanced", max_iter=500, random_state=42)),
    ])


def style_model():
    return CatBoostClassifier(iterations=350, depth=5, learning_rate=.055, l2_leaf_reg=6,
                              thread_count=2, allow_writing_files=False, verbose=False, random_seed=42)


def score_texts(bundle, texts):
    scores = np.zeros(len(texts), dtype=np.float64)
    if bundle["weight"] > 0:
        scores += bundle["weight"] * bundle["text"].decision_function([excerpts(s) for s in texts])
    if bundle["weight"] < 1:
        scores += (1 - bundle["weight"]) * bundle["style"].predict(style_features(texts), prediction_type="RawFormulaVal")
    return scores
