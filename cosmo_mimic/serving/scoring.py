from __future__ import annotations

from dataclasses import dataclass

from ..core.models import Product, Triple
from ..core.text import contains_phrase, cosine_text, significant_token_set, token_set
from .feature_store import triple_terms


@dataclass(frozen=True)
class ScoringWeights:
    lexical: float = 0.28
    knowledge_graph: float = 0.57
    popularity: float = 0.15


DEFAULT_SCORING_WEIGHTS = ScoringWeights()


def lexical_score(query: str, product: Product) -> float:
    return cosine_text(query, product.text())


def knowledge_graph_score(
    query_terms: set[str],
    query_kg_terms: set[str],
    query_triples: tuple[Triple, ...],
    product: Product,
    product_triples: tuple[Triple, ...],
) -> float:
    if not query_triples:
        return 0.0
    direct_triples = tuple(triple for triple in query_triples if product.sku in triple.product_ids)
    product_terms = significant_token_set(product.text()) | triple_terms(product_triples)
    evidence_terms = triple_terms(direct_triples or query_triples)
    overlap_terms = (query_terms | evidence_terms | query_kg_terms) & product_terms
    if not direct_triples and len(overlap_terms) < 2:
        return 0.0
    overlap = len(overlap_terms) / max(len(query_terms | evidence_terms | query_kg_terms), 1)
    direct_behavior_boost = 0.46 if direct_triples else 0.0
    quality_source = direct_triples or product_triples
    relation_quality = sum((triple.plausibility_score + triple.typicality_score) / 2 for triple in quality_source) / max(
        len(quality_source), 1
    )
    indirect_cap = 0.28 if not direct_triples else 1.0
    return min(indirect_cap, (0.4 * overlap) + direct_behavior_boost + (0.14 * relation_quality))


def blend_scores(
    lexical: float, knowledge_graph: float, popularity: float, weights: ScoringWeights = DEFAULT_SCORING_WEIGHTS
) -> float:
    return (weights.lexical * lexical) + (weights.knowledge_graph * knowledge_graph) + (weights.popularity * popularity)


def product_evidence(product: Product, query_triples: tuple[Triple, ...]) -> tuple[Triple, ...]:
    product_terms = token_set(product.text())
    direct = []
    for triple in query_triples:
        if product.sku not in triple.product_ids:
            continue
        source_matches_product = contains_phrase(product.text(), triple.source_entity)
        need_matches_product = triple.relation in {"xWant", "xNeed"} and bool(
            token_set(triple.target_entity) & product_terms
        )
        if source_matches_product or need_matches_product:
            direct.append(triple)
    if direct:
        return tuple(direct)
    return tuple(triple for triple in query_triples if product.sku in triple.product_ids)