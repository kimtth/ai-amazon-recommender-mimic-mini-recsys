from __future__ import annotations

from ..core.models import Product, Recommendation, Triple
from ..core.text import significant_token_set
from .feature_store import AsyncCacheStore, FeatureStore, triple_terms
from .scoring import ScoringWeights, blend_scores, knowledge_graph_score, lexical_score, product_evidence


class CosmoRecommender:
    def __init__(
        self,
        products: tuple[Product, ...],
        features: FeatureStore,
        cache: AsyncCacheStore,
        scoring_weights: ScoringWeights = ScoringWeights(),
    ) -> None:
        self.products = products
        self.features = features
        self.cache = cache
        self.scoring_weights = scoring_weights

    def recommend(self, query: str, top: int = 5) -> tuple[bool, tuple[Recommendation, ...]]:
        cache_hit, query_triples = self.cache.lookup(query)
        if not cache_hit:
            self.cache.batch_refresh(self.features)
            cache_hit, query_triples = self.cache.lookup(query)
        if not query_triples:
            query_triples = self._retrieve_uncached_triples(query)
        query_terms = significant_token_set(query)
        query_kg_terms = triple_terms(query_triples)
        recommendations: list[Recommendation] = []
        for product in self.products:
            product_triples = self.features.product_features.get(product.sku, ())
            lexical = lexical_score(query, product)
            kg = knowledge_graph_score(query_terms, query_kg_terms, query_triples, product, product_triples)
            score = blend_scores(lexical, kg, product.popularity, self.scoring_weights)
            evidence = product_evidence(product, query_triples)[:3]
            recommendations.append(
                Recommendation(
                    product=product,
                    score=score,
                    lexical_score=lexical,
                    kg_score=kg,
                    popularity_score=product.popularity,
                    evidence=evidence,
                )
            )
        return cache_hit, tuple(sorted(recommendations, key=lambda item: item.score, reverse=True)[:top])

    def _retrieve_uncached_triples(self, query: str) -> tuple[Triple, ...]:
        query_terms = significant_token_set(query)
        seen: set[str] = set()
        matches: list[Triple] = []
        fallback: list[Triple] = []
        for triples in self.features.product_features.values():
            for triple in triples:
                if triple.id in seen:
                    continue
                source_overlap = query_terms & significant_token_set(triple.source_entity)
                entity_overlap = query_terms & triple_terms((triple,))
                if source_overlap or len(entity_overlap) >= 2:
                    seen.add(triple.id)
                    matches.append(triple)
                elif entity_overlap:
                    fallback.append(triple)
        return tuple(matches or fallback)
