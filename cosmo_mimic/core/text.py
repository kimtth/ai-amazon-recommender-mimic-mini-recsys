from __future__ import annotations

import math
import re
import hashlib
from typing import Iterable


WORD_RE = re.compile(r"[a-z0-9]+")
EMBEDDING_DIM = 256
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "for",
    "from",
    "in",
    "is",
    "of",
    "or",
    "the",
    "to",
    "with",
}


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(WORD_RE.findall(text.lower()))


def normalize(text: str) -> str:
    return " ".join(tokenize(text))


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def significant_token_set(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOP_WORDS}


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def cosine_text(left: str, right: str) -> float:
    left_embedding = text_embedding(left)
    right_embedding = text_embedding(right)
    if not left_embedding or not right_embedding:
        return 0.0
    dot = sum(left_embedding[index] * right_embedding[index] for index in range(EMBEDDING_DIM))
    left_norm = math.sqrt(sum(value * value for value in left_embedding))
    right_norm = math.sqrt(sum(value * value for value in right_embedding))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def text_embedding(text: str) -> tuple[float, ...]:
    tokens = tokenize(text)
    if not tokens:
        return tuple()

    vector = [0.0] * EMBEDDING_DIM
    for token in tokens:
        for feature in _embedding_features(token):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % EMBEDDING_DIM
            sign = 1.0 if (digest[4] & 1) else -1.0
            vector[index] += sign
    return tuple(vector)


def _embedding_features(token: str) -> tuple[str, ...]:
    features = [f"tok:{token}"]
    if len(token) >= 3:
        for ngram_size in (3, 4):
            if len(token) < ngram_size:
                continue
            for start in range(0, len(token) - ngram_size + 1):
                features.append(f"ng:{token[start:start + ngram_size]}")
    return tuple(features)


def contains_phrase(text: str, phrase: str) -> bool:
    return normalize(phrase) in normalize(text)