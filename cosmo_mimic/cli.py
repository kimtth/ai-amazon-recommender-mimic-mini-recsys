from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .workflow.pipeline import load_recommender, run_pipeline


LLM_PROVIDER_CHOICES = ("scripted", "openai", "azure-entra")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini COSMO pipeline mimic for e-commerce recommendation.")
    subparsers = parser.add_subparsers(dest="command")

    demo = subparsers.add_parser("demo", help="Run the full data-to-recommender pipeline.")
    demo.add_argument("--query", default="shoes for pregnant women")
    demo.add_argument("--top", type=int, default=5)
    demo.add_argument("--output", default="artifacts")
    demo.add_argument("--llm", choices=LLM_PROVIDER_CHOICES, default="scripted")
    demo.add_argument("--json", action="store_true")

    build = subparsers.add_parser("build", help="Build pipeline artifacts only.")
    build.add_argument("--output", default="artifacts")
    build.add_argument("--llm", choices=LLM_PROVIDER_CHOICES, default="scripted")

    recommend = subparsers.add_parser("recommend", help="Recommend from existing artifacts.")
    recommend.add_argument("query")
    recommend.add_argument("--top", type=int, default=5)
    recommend.add_argument("--output", default="artifacts")
    recommend.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "demo"
    if command == "demo":
        result = run_pipeline(Path(args.output), query=args.query, top=args.top, llm_provider=args.llm)
        if args.json:
            print(json.dumps({"summary": result.summary, "recommendations": [item.to_dict() for item in result.recommendations]}, indent=2))
            return
        _print_demo(result.summary, result.output_dir, result.recommendations)
        return
    if command == "build":
        result = run_pipeline(Path(args.output), llm_provider=args.llm)
        print(json.dumps(result.summary, indent=2))
        return
    if command == "recommend":
        recommender = load_recommender(Path(args.output))
        cache_hit, recommendations = recommender.recommend(args.query, top=args.top)
        payload = {"query": args.query, "cache_hit": cache_hit, "recommendations": [item.to_dict() for item in recommendations]}
        if args.json:
            print(json.dumps(payload, indent=2))
            return
        print(f"Query: {args.query}")
        print(f"Cache: {'hit' if cache_hit else 'miss -> batch refresh -> hit' if recommendations else 'miss'}")
        for index, item in enumerate(recommendations, start=1):
            print(f"{index}. {item.product.title} [{item.product.sku}] score={item.score:.3f} kg={item.kg_score:.3f} lexical={item.lexical_score:.3f}")
            for triple in item.evidence[:2]:
                print(f"   evidence: <{triple.source_entity}, {triple.relation}, {triple.target_entity}>")
        return
    parser.print_help()


def _print_demo(summary: dict[str, object], output_dir: Path, recommendations: tuple[object, ...]) -> None:
    print("COSMO mimic e2e pipeline complete")
    print(f"LLM provider: {summary['llm_provider']}")
    print(
        "Behavior pairs: "
        f"{summary['raw_behavior_pairs']} raw -> {summary['pruned_behavior_pairs']} pruned"
    )
    print(
        "Candidates: "
        f"{summary['raw_llm_candidates']} raw -> {summary['after_rule_filter']} rule-filtered -> "
        f"{summary['after_similarity_filter']} similarity-filtered -> {summary['critic_kept_candidates']} critic-kept"
    )
    print(f"Knowledge graph: {summary['knowledge_graph']}")
    print(f"Artifacts written to: {output_dir}")
    print("")
    print(f"Demo query: {summary['demo_query']} cache={'hit' if summary['demo_cache_hit'] else 'miss'}")
    for index, item in enumerate(recommendations, start=1):
        print(f"{index}. {item.product.title} [{item.product.sku}] score={item.score:.3f} kg={item.kg_score:.3f} lexical={item.lexical_score:.3f}")
        for triple in item.evidence[:2]:
            print(f"   evidence: <{triple.source_entity}, {triple.relation}, {triple.target_entity}>")