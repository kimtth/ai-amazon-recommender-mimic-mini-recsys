from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


BehaviorKind = Literal["query_purchase", "co_purchase"]


@dataclass(frozen=True)
class Product:
    sku: str
    title: str
    product_type: str
    category: str
    attributes: tuple[str, ...]
    description: str
    popularity: float

    def text(self) -> str:
        return " ".join((self.title, self.product_type, self.category, self.description, *self.attributes))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BehaviorPair:
    id: str
    kind: BehaviorKind
    query: str | None
    product_ids: tuple[str, ...]
    clicks: int
    purchases: int
    sessions: int
    query_specificity: float
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KnowledgeCandidate:
    id: str
    behavior_id: str
    kind: BehaviorKind
    query: str | None
    product_ids: tuple[str, ...]
    source_entity: str
    relation: str
    target_entity: str
    explanation: str
    llm_provider: str
    prompt_relation_set: tuple[str, ...]
    raw_text: str
    seed_quality: float
    removed_by: str | None = None

    def assertion_text(self) -> str:
        return f"{self.source_entity} {self.relation} {self.target_entity} {self.explanation}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeCandidate":
        return cls(
            id=data["id"],
            behavior_id=data["behavior_id"],
            kind=data["kind"],
            query=data.get("query"),
            product_ids=tuple(data["product_ids"]),
            source_entity=data["source_entity"],
            relation=data["relation"],
            target_entity=data["target_entity"],
            explanation=data["explanation"],
            llm_provider=data["llm_provider"],
            prompt_relation_set=tuple(data["prompt_relation_set"]),
            raw_text=data["raw_text"],
            seed_quality=float(data["seed_quality"]),
            removed_by=data.get("removed_by"),
        )


@dataclass(frozen=True)
class Annotation:
    candidate_id: str
    complete: bool
    relevant: bool
    informative: bool
    plausible: bool
    typical: bool
    sampling_weight: float

    def plausibility_label(self) -> float:
        return sum((self.complete, self.relevant, self.informative, self.plausible)) / 4

    def typicality_label(self) -> float:
        return 1.0 if self.typical else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: KnowledgeCandidate
    plausibility_score: float
    typicality_score: float
    kept: bool

    def to_dict(self) -> dict[str, Any]:
        data = self.candidate.to_dict()
        data.update(
            {
                "plausibility_score": round(self.plausibility_score, 4),
                "typicality_score": round(self.typicality_score, 4),
                "kept": self.kept,
            }
        )
        return data


@dataclass(frozen=True)
class Triple:
    id: str
    source_entity: str
    relation: str
    target_entity: str
    behavior_id: str
    product_ids: tuple[str, ...]
    query: str | None
    plausibility_score: float
    typicality_score: float
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Recommendation:
    product: Product
    score: float
    lexical_score: float
    kg_score: float
    popularity_score: float
    evidence: tuple[Triple, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.product.sku,
            "title": self.product.title,
            "score": round(self.score, 4),
            "lexical_score": round(self.lexical_score, 4),
            "kg_score": round(self.kg_score, 4),
            "popularity_score": round(self.popularity_score, 4),
            "evidence": [triple.to_dict() for triple in self.evidence],
        }