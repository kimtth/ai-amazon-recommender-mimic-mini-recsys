from __future__ import annotations

from ..core.models import ScoredCandidate, Triple


def build_knowledge_graph(scored: tuple[ScoredCandidate, ...]) -> tuple[Triple, ...]:
    triples: list[Triple] = []
    for index, item in enumerate((candidate for candidate in scored if candidate.kept), start=1):
        candidate = item.candidate
        triples.append(
            Triple(
                id=f"kg-{index:04d}",
                source_entity=candidate.source_entity,
                relation=candidate.relation,
                target_entity=candidate.target_entity,
                behavior_id=candidate.behavior_id,
                product_ids=candidate.product_ids,
                query=candidate.query,
                plausibility_score=item.plausibility_score,
                typicality_score=item.typicality_score,
                explanation=candidate.explanation,
            )
        )
    return tuple(triples)


def graph_summary(triples: tuple[Triple, ...]) -> dict[str, object]:
    nodes = {triple.source_entity for triple in triples} | {triple.target_entity for triple in triples}
    relations: dict[str, int] = {}
    for triple in triples:
        relations[triple.relation] = relations.get(triple.relation, 0) + 1
    return {"nodes": len(nodes), "edges": len(triples), "relations": relations}