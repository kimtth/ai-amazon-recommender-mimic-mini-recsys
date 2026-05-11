from __future__ import annotations


ScriptedResponse = tuple[str, str, str, str, float]


SCRIPTED_RESPONSES: dict[str, tuple[ScriptedResponse, ...]] = {
    "b001": (
        ("pregnant women", "xWant", "stable footing", "Pregnancy can change balance, so stable footing is a typical shopping intent.", 0.95),
        ("slip-resistant shoe", "used_for_audience", "pregnant women", "The shoe addresses traction and stability needs for the audience in the query.", 0.91),
        ("shoes for pregnant women", "isA", "shoes for pregnant women", "This repeats the input wording.", 0.1),
        ("customers", "cause", "people like it", "Customers bought them together because they like them.", 0.05),
    ),
    "b002": (
        ("puffer coat", "capableOf", "providing warmth", "A puffer coat satisfies the warmth intent behind a broad winter clothing query.", 0.94),
        ("winter clothes", "used_for_function", "cold-weather protection", "The search implies protection against cold conditions.", 0.88),
        ("puffer coat", "isA", "puffer coat", "The product is a puffer coat.", 0.12),
        ("customer", "usedFor", "same reason", "The customer bought it for the same reason.", 0.05),
    ),
    "b003": (
        ("wall art", "used_for_event", "home decoration", "Wall art creates a visual focal point when decorating a home.", 0.91),
        ("decorative pillow cover", "used_for_event", "room refresh", "Pillow covers add texture and color during home decoration.", 0.86),
        ("home", "used_in_location", "home", "This only repeats the location from the query.", 0.15),
        ("decor products", "usedFor", "nice item", "People buy decor because it is nice.", 0.07),
    ),
    "b004": (
        ("camping air mattress", "used_for_event", "overnight camping comfort", "A broad camping query often branches into sleep comfort needs.", 0.88),
        ("winter boots", "used_for_event", "winter camping", "Camping navigation can branch by season and terrain.", 0.82),
        ("camping", "isA", "camping", "This paraphrases the original broad query.", 0.1),
        ("campers", "xWant", "useful product", "Campers want useful products.", 0.08),
    ),
    "b005": (
        ("camera case and camera screen protector", "capableOf", "protecting camera", "Both accessories protect fragile camera surfaces during storage or travel.", 0.9),
        ("camera case", "used_with", "camera screen protector", "The products are complementary camera-protection accessories.", 0.84),
        ("camera case", "isA", "camera case", "The product is a camera case.", 0.12),
        ("customers", "cause", "bought together because they like them", "Circular co-purchase rationale.", 0.05),
    ),
}