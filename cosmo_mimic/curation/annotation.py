from __future__ import annotations

from ..core.models import Annotation, BehaviorPair, KnowledgeCandidate, Product
from ..core.text import cosine_text, tokenize


def annotate_candidates(
    candidates: tuple[KnowledgeCandidate, ...],
    pairs_by_id: dict[str, BehaviorPair],
    products_by_id: dict[str, Product],
) -> tuple[Annotation, ...]:
    annotations: list[Annotation] = []
    for candidate in candidates:
        pair = pairs_by_id[candidate.behavior_id]
        product_popularity = sum(products_by_id[sku].popularity for sku in candidate.product_ids) / len(candidate.product_ids)
        behavior_frequency = pair.purchases / max(pair.sessions, 1)
        sampling_weight = round((0.65 * behavior_frequency) + (0.35 * product_popularity), 4)
        complete = len(tokenize(candidate.explanation)) >= 7
        relevant = _is_relevant(candidate, products_by_id)
        informative = candidate.relation != "isA" and cosine_text(candidate.target_entity, candidate.source_entity) < 0.7
        plausible = candidate.seed_quality >= 0.55 and relevant and informative
        typical = candidate.seed_quality >= 0.78 and sampling_weight >= 0.55
        annotations.append(
            Annotation(
                candidate_id=candidate.id,
                complete=complete,
                relevant=relevant,
                informative=informative,
                plausible=plausible,
                typical=typical,
                sampling_weight=sampling_weight,
            )
        )
    return tuple(annotations)


def _is_relevant(candidate: KnowledgeCandidate, products_by_id: dict[str, Product]) -> bool:
    product_text = " ".join(products_by_id[sku].text() for sku in candidate.product_ids).lower()
    query_text = (candidate.query or "").lower()
    assertion = f"{candidate.source_entity} {candidate.target_entity} {candidate.explanation}".lower()
    overlap = set(tokenize(assertion)) & set(tokenize(product_text + " " + query_text))
    return len(overlap) >= 1