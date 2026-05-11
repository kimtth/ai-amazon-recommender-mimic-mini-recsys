from __future__ import annotations

from ..core.models import BehaviorPair, Product


def build_catalog() -> tuple[Product, ...]:
    return (
        Product(
            sku="shoe-slip-001",
            title="CloudStep Slip-Resistant Walking Shoe",
            product_type="slip-resistant shoe",
            category="footwear",
            attributes=("slip resistant", "stable", "cushioned", "low heel"),
            description="A supportive walking shoe for wet floors and long periods of standing.",
            popularity=0.88,
        ),
        Product(
            sku="shoe-run-002",
            title="AeroRun Lightweight Running Shoe",
            product_type="running shoe",
            category="footwear",
            attributes=("lightweight", "breathable", "springy"),
            description="A fast trainer for running workouts and gym sessions.",
            popularity=0.92,
        ),
        Product(
            sku="maternity-band-003",
            title="Everyday Belly Support Band",
            product_type="maternity support band",
            category="maternity",
            attributes=("adjustable", "back support", "soft"),
            description="A support band for pregnancy belly and lower back comfort.",
            popularity=0.74,
        ),
        Product(
            sku="coat-puffer-004",
            title="SummitShield Insulated Puffer Coat",
            product_type="puffer coat",
            category="outerwear",
            attributes=("warm", "insulated", "wind resistant", "long sleeve"),
            description="A cold-weather coat for winter commutes and outdoor errands.",
            popularity=0.89,
        ),
        Product(
            sku="thermal-base-005",
            title="HeatNest Thermal Base Layer",
            product_type="thermal base layer",
            category="outerwear",
            attributes=("warm", "thermal", "moisture wicking"),
            description="A layering shirt for winter sports and cold-weather clothing systems.",
            popularity=0.79,
        ),
        Product(
            sku="camera-case-006",
            title="ShellGuard Compact Camera Case",
            product_type="camera case",
            category="electronics accessories",
            attributes=("protective", "shock absorbing", "portable"),
            description="A travel case that protects compact cameras from bumps and scratches.",
            popularity=0.76,
        ),
        Product(
            sku="screen-protector-007",
            title="ClearShield Camera Screen Protector",
            product_type="camera screen protector",
            category="electronics accessories",
            attributes=("protective", "scratch resistant", "clear"),
            description="A clear protector for preventing camera screen scratches.",
            popularity=0.71,
        ),
        Product(
            sku="wall-art-008",
            title="Gallery Grid Wall Art Set",
            product_type="wall art",
            category="home decor",
            attributes=("decorative", "visual focal point", "hangable"),
            description="A coordinated set of prints for refreshing a living room or hallway.",
            popularity=0.8,
        ),
        Product(
            sku="pillow-cover-009",
            title="Textured Decorative Pillow Cover",
            product_type="decorative pillow cover",
            category="home decor",
            attributes=("decorative", "soft texture", "color accent"),
            description="A pillow cover that adds texture and color to a sofa or bed.",
            popularity=0.83,
        ),
        Product(
            sku="air-mattress-010",
            title="TrailRest Compact Air Mattress",
            product_type="camping air mattress",
            category="camping",
            attributes=("portable", "sleep support", "inflatable"),
            description="An inflatable mattress for overnight comfort at a campsite.",
            popularity=0.84,
        ),
        Product(
            sku="winter-boots-011",
            title="FrostGrip Winter Hiking Boots",
            product_type="winter boots",
            category="footwear",
            attributes=("warm", "traction", "water resistant"),
            description="Boots for winter camping, hiking, and slippery trails.",
            popularity=0.81,
        ),
        Product(
            sku="gaming-mouse-012",
            title="FlashClick RGB Gaming Mouse",
            product_type="gaming mouse",
            category="electronics accessories",
            attributes=("rgb", "high dpi", "programmable buttons"),
            description="A mouse for PC gaming and fast cursor control.",
            popularity=0.86,
        ),
    )


def build_raw_behavior_pairs() -> tuple[BehaviorPair, ...]:
    return (
        BehaviorPair(
            id="b001",
            kind="query_purchase",
            query="shoes for pregnant women",
            product_ids=("shoe-slip-001",),
            clicks=98,
            purchases=63,
            sessions=120,
            query_specificity=0.32,
            note="Broad query whose best product has no pregnancy keyword.",
        ),
        BehaviorPair(
            id="b002",
            kind="query_purchase",
            query="winter clothes",
            product_ids=("coat-puffer-004",),
            clicks=87,
            purchases=51,
            sessions=100,
            query_specificity=0.28,
            note="Broad apparel query where warmth is implicit.",
        ),
        BehaviorPair(
            id="b003",
            kind="query_purchase",
            query="how to decorate a home",
            product_ids=("wall-art-008", "pillow-cover-009"),
            clicks=71,
            purchases=38,
            sessions=90,
            query_specificity=0.25,
            note="Outcome query that maps to multiple decor product types.",
        ),
        BehaviorPair(
            id="b004",
            kind="query_purchase",
            query="camping",
            product_ids=("air-mattress-010", "winter-boots-011"),
            clicks=77,
            purchases=39,
            sessions=95,
            query_specificity=0.18,
            note="Navigation-style broad query with branchable intents.",
        ),
        BehaviorPair(
            id="b005",
            kind="co_purchase",
            query=None,
            product_ids=("camera-case-006", "screen-protector-007"),
            clicks=0,
            purchases=44,
            sessions=58,
            query_specificity=1.0,
            note="Complementary camera protection accessories.",
        ),
        BehaviorPair(
            id="b006",
            kind="co_purchase",
            query=None,
            product_ids=("gaming-mouse-012", "coat-puffer-004"),
            clicks=0,
            purchases=5,
            sessions=80,
            query_specificity=1.0,
            note="Noisy unrelated same-session purchase pair to be pruned.",
        ),
    )


def prune_behavior_pairs(
    pairs: tuple[BehaviorPair, ...], products_by_id: dict[str, Product]
) -> tuple[BehaviorPair, ...]:
    kept: list[BehaviorPair] = []
    compatible = {
        frozenset(("electronics accessories",)),
        frozenset(("home decor",)),
        frozenset(("camping", "footwear")),
    }
    for pair in pairs:
        purchase_rate = pair.purchases / max(pair.sessions, 1)
        click_rate = pair.clicks / max(pair.sessions, 1)
        if pair.kind == "query_purchase":
            if purchase_rate >= 0.35 and click_rate >= 0.45:
                kept.append(pair)
            continue
        categories = frozenset(products_by_id[sku].category for sku in pair.product_ids)
        if categories in compatible and purchase_rate >= 0.35:
            kept.append(pair)
    return tuple(kept)