from __future__ import annotations

from dataclasses import dataclass

from ..core.models import BehaviorPair, Product, Triple
from ..core.text import normalize, significant_token_set


@dataclass(frozen=True)
class FeatureStore:
    query_features: dict[str, tuple[Triple, ...]]
    product_features: dict[str, tuple[Triple, ...]]
    navigation_features: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, object]:
        return {
            "query_features": {
                query: [triple.to_dict() for triple in triples]
                for query, triples in self.query_features.items()
            },
            "product_features": {
                sku: [triple.to_dict() for triple in triples]
                for sku, triples in self.product_features.items()
            },
            "navigation_features": self.navigation_features,
        }


@dataclass
class AsyncCacheStore:
    preloaded: dict[str, tuple[Triple, ...]]
    pending: dict[str, int]

    def lookup(self, query: str) -> tuple[bool, tuple[Triple, ...]]:
        key = normalize(query)
        if key in self.preloaded:
            return True, self.preloaded[key]
        self.pending[key] = self.pending.get(key, 0) + 1
        return False, ()

    def batch_refresh(self, feature_store: FeatureStore) -> None:
        for key in tuple(self.pending):
            if key in feature_store.query_features:
                self.preloaded[key] = feature_store.query_features[key]
                del self.pending[key]

    def to_dict(self) -> dict[str, object]:
        return {
            "preloaded_queries": sorted(self.preloaded),
            "pending_queries": self.pending,
        }


def build_feature_store(triples: tuple[Triple, ...], products: tuple[Product, ...]) -> FeatureStore:
    query_features: dict[str, list[Triple]] = {}
    product_features: dict[str, list[Triple]] = {product.sku: [] for product in products}
    navigation_features: dict[str, set[str]] = {}
    for triple in triples:
        if triple.query:
            query_features.setdefault(normalize(triple.query), []).append(triple)
            navigation_features.setdefault(normalize(triple.query), set()).add(triple.target_entity)
        for sku in triple.product_ids:
            product_features.setdefault(sku, []).append(triple)
    return FeatureStore(
        query_features={query: tuple(items) for query, items in query_features.items()},
        product_features={sku: tuple(items) for sku, items in product_features.items()},
        navigation_features={query: tuple(sorted(values)) for query, values in navigation_features.items()},
    )


def build_cache(feature_store: FeatureStore, behavior_pairs: tuple[BehaviorPair, ...]) -> AsyncCacheStore:
    frequent_queries = {
        normalize(pair.query or "")
        for pair in behavior_pairs
        if pair.query and pair.sessions >= 90 and pair.purchases / max(pair.sessions, 1) >= 0.4
    }
    return AsyncCacheStore(
        preloaded={query: feature_store.query_features[query] for query in frequent_queries if query in feature_store.query_features},
        pending={},
    )


def triple_terms(triples: tuple[Triple, ...]) -> set[str]:
    terms: set[str] = set()
    for triple in triples:
        terms |= significant_token_set(triple.source_entity)
        terms |= significant_token_set(triple.target_entity)
    return terms