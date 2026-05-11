from __future__ import annotations

from ..core.models import BehaviorPair, Product


SEED_RELATIONS = ("usedFor", "capableOf", "isA", "cause")

CANONICAL_RELATIONS = (
    "used_for_function",
    "used_for_event",
    "used_for_audience",
    "used_in_location",
    "used_in_body",
    "used_with",
    "capableOf",
    "isA",
    "cause",
    "xWant",
    "xNeed",
)


def build_generation_prompt(
    pair: BehaviorPair, products: tuple[Product, ...], relation_set: tuple[str, ...]
) -> str:
    product_lines = "\n".join(
        f"- {product.sku}: {product.title}; type={product.product_type}; attributes={', '.join(product.attributes)}"
        for product in products
    )
    query_line = f"Query: {pair.query}" if pair.query else "Query: none; co-purchase behavior"
    return f"""You are COSMO-LM for e-commerce commonsense mining.
Given one customer behavior pair, generate numbered candidate commonsense assertions.
Use only these relation labels: {', '.join(relation_set)}.
Return JSON objects with source_entity, relation, target_entity, and explanation.
Avoid direct paraphrases of the query or product title.

Behavior kind: {pair.kind}
{query_line}
Products:
{product_lines}
"""