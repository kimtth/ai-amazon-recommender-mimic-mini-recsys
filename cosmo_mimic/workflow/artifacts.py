from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.models import Annotation, BehaviorPair, KnowledgeCandidate, Product, Recommendation, ScoredCandidate, Triple
from ..core.storage import read_json, write_json, write_jsonl
from ..knowledge.graph import graph_summary
from ..serving.feature_store import AsyncCacheStore, FeatureStore


def write_pipeline_artifacts(
    output_dir: Path,
    products: tuple[Product, ...],
    raw_pairs: tuple[BehaviorPair, ...],
    pruned_pairs: tuple[BehaviorPair, ...],
    raw_candidates: tuple[KnowledgeCandidate, ...],
    rule_filtered: tuple[KnowledgeCandidate, ...],
    similarity_filtered: tuple[KnowledgeCandidate, ...],
    annotations: tuple[Annotation, ...],
    scored: tuple[ScoredCandidate, ...],
    triples: tuple[Triple, ...],
    feature_store: FeatureStore,
    cache_store: AsyncCacheStore,
    recommendations: tuple[Recommendation, ...],
    summary: dict[str, object],
) -> None:
    write_json(output_dir / "ingestion" / "catalog.json", [product.to_dict() for product in products])
    write_jsonl(output_dir / "ingestion" / "behavior_raw.jsonl", (pair.to_dict() for pair in raw_pairs))
    write_jsonl(output_dir / "ingestion" / "behavior_pruned.jsonl", (pair.to_dict() for pair in pruned_pairs))

    write_jsonl(output_dir / "generation" / "llm_candidates_raw.jsonl", (candidate.to_dict() for candidate in raw_candidates))

    write_jsonl(output_dir / "curation" / "llm_candidates_rule_filtered.jsonl", (candidate.to_dict() for candidate in rule_filtered))
    write_jsonl(
        output_dir / "curation" / "llm_candidates_similarity_filtered.jsonl",
        (candidate.to_dict() for candidate in similarity_filtered),
    )
    write_jsonl(output_dir / "curation" / "human_annotations.jsonl", (annotation.to_dict() for annotation in annotations))
    write_jsonl(output_dir / "curation" / "critic_scored_candidates.jsonl", (item.to_dict() for item in scored))

    write_json(
        output_dir / "knowledge" / "knowledge_graph.json",
        {"summary": graph_summary(triples), "triples": [triple.to_dict() for triple in triples]},
    )

    write_json(output_dir / "serving" / "feature_store.json", feature_store.to_dict())
    write_json(output_dir / "serving" / "cache_store.json", cache_store.to_dict())
    write_json(output_dir / "serving" / "recommendations.json", [item.to_dict() for item in recommendations])

    write_json(output_dir / "summary" / "run_summary.json", summary)


def load_products(output_dir: Path) -> tuple[Product, ...]:
    catalog_path = _resolve_artifact_path(output_dir, "ingestion/catalog.json", "catalog.json")
    return tuple(Product(**row) for row in read_json(catalog_path))


def load_triples(output_dir: Path) -> tuple[Triple, ...]:
    graph_path = _resolve_artifact_path(output_dir, "knowledge/knowledge_graph.json", "knowledge_graph.json")
    graph_payload = read_json(graph_path)
    return tuple(_triple_from_dict(row) for row in graph_payload["triples"])


def _resolve_artifact_path(output_dir: Path, preferred: str, fallback: str) -> Path:
    preferred_path = output_dir / preferred
    if preferred_path.exists():
        return preferred_path
    return output_dir / fallback


def _triple_from_dict(row: dict[str, Any]) -> Triple:
    return Triple(
        id=row["id"],
        source_entity=row["source_entity"],
        relation=row["relation"],
        target_entity=row["target_entity"],
        behavior_id=row["behavior_id"],
        product_ids=tuple(row["product_ids"]),
        query=row.get("query"),
        plausibility_score=float(row["plausibility_score"]),
        typicality_score=float(row["typicality_score"]),
        explanation=row["explanation"],
    )