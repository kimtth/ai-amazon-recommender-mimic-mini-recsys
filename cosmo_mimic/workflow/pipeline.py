from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..core.models import Recommendation
from ..curation.annotation import annotate_candidates
from ..curation.classifier import score_candidates
from ..curation.filters import rule_based_filter, similarity_filter
from ..generation.candidates import generate_candidates
from ..generation.providers import make_llm
from ..ingestion.data import build_catalog, build_raw_behavior_pairs, prune_behavior_pairs
from ..knowledge.graph import build_knowledge_graph, graph_summary
from ..serving.feature_store import build_cache, build_feature_store
from ..serving.recommender import CosmoRecommender
from .artifacts import load_products, load_triples, write_pipeline_artifacts


@dataclass(frozen=True)
class PipelineResult:
    output_dir: Path
    summary: dict[str, object]
    cache_hit: bool
    recommendations: tuple[Recommendation, ...]


def run_pipeline(
    output_dir: Path,
    query: str = "shoes for pregnant women",
    top: int = 5,
    llm_provider: str = "scripted",
) -> PipelineResult:
    products = build_catalog()
    products_by_id = {product.sku: product for product in products}
    raw_pairs = build_raw_behavior_pairs()
    pruned_pairs = prune_behavior_pairs(raw_pairs, products_by_id)
    pairs_by_id = {pair.id: pair for pair in pruned_pairs}

    llm = make_llm(llm_provider)
    raw_candidates = generate_candidates(pruned_pairs, products_by_id, llm)
    rule_filtered = rule_based_filter(raw_candidates, products_by_id)
    similarity_filtered = similarity_filter(rule_filtered, products_by_id)
    annotations = annotate_candidates(similarity_filtered, pairs_by_id, products_by_id)
    scored = score_candidates(similarity_filtered, annotations)
    triples = build_knowledge_graph(scored)
    feature_store = build_feature_store(triples, products)
    cache_store = build_cache(feature_store, pruned_pairs)
    recommender = CosmoRecommender(products, feature_store, cache_store)
    cache_hit, recommendations = recommender.recommend(query, top=top)

    interim_steps = (
        {
            "step": "ingestion_raw",
            "description": "Create raw behavior pairs from synthetic catalog behavior.",
            "records": len(raw_pairs),
            "artifact": "ingestion/behavior_raw.jsonl",
        },
        {
            "step": "ingestion_pruned",
            "description": "Prune low-signal behavior pairs.",
            "records": len(pruned_pairs),
            "artifact": "ingestion/behavior_pruned.jsonl",
        },
        {
            "step": "generation_raw",
            "description": "Generate commonsense candidates from LLM provider.",
            "records": len(raw_candidates),
            "artifact": "generation/llm_candidates_raw.jsonl",
        },
        {
            "step": "curation_rule_filter",
            "description": "Apply rule-based filtering to remove generic and circular candidates.",
            "records": len(rule_filtered),
            "artifact": "curation/llm_candidates_rule_filtered.jsonl",
        },
        {
            "step": "curation_similarity_filter",
            "description": "Apply similarity filtering to remove paraphrase-like candidates.",
            "records": len(similarity_filtered),
            "artifact": "curation/llm_candidates_similarity_filtered.jsonl",
        },
        {
            "step": "annotation",
            "description": "Create annotation mimic labels.",
            "records": len(annotations),
            "artifact": "curation/human_annotations.jsonl",
        },
        {
            "step": "critic",
            "description": "Score and keep candidates via critic classifier.",
            "records": sum(1 for item in scored if item.kept),
            "artifact": "curation/critic_scored_candidates.jsonl",
        },
        {
            "step": "knowledge_graph",
            "description": "Build accepted triples into the knowledge graph.",
            "records": len(triples),
            "artifact": "knowledge/knowledge_graph.json",
        },
        {
            "step": "serving_features",
            "description": "Build feature store and cache entries.",
            "records": len(feature_store.query_features),
            "artifact": "serving/feature_store.json",
        },
        {
            "step": "serving_recommendations",
            "description": "Serve ranked recommendations for the demo query.",
            "records": len(recommendations),
            "artifact": "serving/recommendations.json",
        },
    )

    summary = {
        "llm_provider": llm.provider_name,
        "raw_behavior_pairs": len(raw_pairs),
        "pruned_behavior_pairs": len(pruned_pairs),
        "raw_llm_candidates": len(raw_candidates),
        "after_rule_filter": len(rule_filtered),
        "after_similarity_filter": len(similarity_filtered),
        "human_annotation_mimic_samples": len(annotations),
        "critic_kept_candidates": sum(1 for item in scored if item.kept),
        "knowledge_graph": graph_summary(triples),
        "feature_store_queries": len(feature_store.query_features),
        "cache": cache_store.to_dict(),
        "demo_query": query,
        "demo_cache_hit": cache_hit,
        "top_recommendation": recommendations[0].product.sku if recommendations else None,
        "interim_steps": interim_steps,
    }

    write_pipeline_artifacts(
        output_dir=output_dir,
        products=products,
        raw_pairs=raw_pairs,
        pruned_pairs=pruned_pairs,
        raw_candidates=raw_candidates,
        rule_filtered=rule_filtered,
        similarity_filtered=similarity_filtered,
        annotations=annotations,
        scored=scored,
        triples=triples,
        feature_store=feature_store,
        cache_store=cache_store,
        recommendations=recommendations,
        summary=summary,
    )
    return PipelineResult(output_dir=output_dir, summary=summary, cache_hit=cache_hit, recommendations=recommendations)


def load_recommender(output_dir: Path) -> CosmoRecommender:
    products = load_products(output_dir)
    triples = load_triples(output_dir)
    feature_store = build_feature_store(triples, products)
    raw_pairs = build_raw_behavior_pairs()
    products_by_id = {product.sku: product for product in products}
    pruned_pairs = prune_behavior_pairs(raw_pairs, products_by_id)
    cache = build_cache(feature_store, pruned_pairs)
    return CosmoRecommender(products, feature_store, cache)