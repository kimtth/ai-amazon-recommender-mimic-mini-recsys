from __future__ import annotations

from collections import Counter

from ..core.models import KnowledgeCandidate, Product
from ..core.text import contains_phrase, cosine_text, normalize, tokenize


GENERIC_TARGETS = {
    "same reason",
    "useful product",
    "nice item",
    "people like it",
    "bought together because they like them",
}


def rule_based_filter(
    candidates: tuple[KnowledgeCandidate, ...], products_by_id: dict[str, Product]
) -> tuple[KnowledgeCandidate, ...]:
    target_counts = Counter(normalize(candidate.target_entity) for candidate in candidates)
    kept: list[KnowledgeCandidate] = []
    seen: set[tuple[str, str, str, str]] = set()
    for candidate in candidates:
        target = normalize(candidate.target_entity)
        source = normalize(candidate.source_entity)
        product_text = " ".join(products_by_id[sku].text() for sku in candidate.product_ids)
        key = (candidate.behavior_id, source, candidate.relation, target)
        if key in seen:
            continue
        seen.add(key)
        if len(tokenize(candidate.explanation)) < 5:
            continue
        if target in GENERIC_TARGETS or target_counts[target] > 2:
            continue
        if target == source:
            continue
        if candidate.query and contains_phrase(candidate.query, candidate.target_entity) and candidate.relation in {"isA", "usedFor"}:
            continue
        if contains_phrase(product_text, candidate.target_entity) and candidate.relation == "isA":
            continue
        kept.append(candidate)
    return tuple(kept)


def similarity_filter(
    candidates: tuple[KnowledgeCandidate, ...], products_by_id: dict[str, Product], threshold: float = 0.78
) -> tuple[KnowledgeCandidate, ...]:
    kept: list[KnowledgeCandidate] = []
    for candidate in candidates:
        input_text = candidate.query or " ".join(products_by_id[sku].text() for sku in candidate.product_ids)
        product_text = " ".join(products_by_id[sku].text() for sku in candidate.product_ids)
        assertion = candidate.assertion_text()
        if cosine_text(assertion, input_text) > threshold:
            continue
        if candidate.relation == "isA" and cosine_text(candidate.target_entity, product_text) > 0.7:
            continue
        kept.append(candidate)
    return tuple(kept)