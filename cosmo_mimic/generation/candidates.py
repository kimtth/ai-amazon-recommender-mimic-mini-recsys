from __future__ import annotations

from ..core.models import BehaviorPair, KnowledgeCandidate, Product
from .prompts import CANONICAL_RELATIONS, SEED_RELATIONS
from .providers import CandidateLLM


def generate_candidates(
    pairs: tuple[BehaviorPair, ...],
    products_by_id: dict[str, Product],
    llm: CandidateLLM,
) -> tuple[KnowledgeCandidate, ...]:
    candidates: list[KnowledgeCandidate] = []
    for pair in pairs:
        products = tuple(products_by_id[sku] for sku in pair.product_ids)
        relation_set = SEED_RELATIONS if pair.id in {"b001", "b002"} else CANONICAL_RELATIONS
        candidates.extend(llm.generate(pair, products, relation_set))
    return tuple(candidates)