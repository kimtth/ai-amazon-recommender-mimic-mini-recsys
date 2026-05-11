from __future__ import annotations

from statistics import mean

from ..core.models import Annotation, KnowledgeCandidate, ScoredCandidate
from ..core.text import cosine_text, tokenize


class CriticClassifier:
    def __init__(self, plausibility_bias: float = 0.0, typicality_bias: float = 0.0) -> None:
        self.plausibility_bias = plausibility_bias
        self.typicality_bias = typicality_bias

    @classmethod
    def train(cls, annotations: tuple[Annotation, ...]) -> "CriticClassifier":
        if not annotations:
            return cls()
        plausibility_bias = mean(item.plausibility_label() for item in annotations) - 0.65
        typicality_bias = mean(item.typicality_label() for item in annotations) - 0.5
        return cls(plausibility_bias=plausibility_bias * 0.2, typicality_bias=typicality_bias * 0.2)

    def score(self, candidate: KnowledgeCandidate) -> ScoredCandidate:
        relation_bonus = 0.12 if candidate.relation in {"xWant", "used_for_audience", "used_for_event", "capableOf"} else 0.04
        explanation_bonus = min(len(tokenize(candidate.explanation)) / 80, 0.18)
        paraphrase_penalty = cosine_text(candidate.source_entity, candidate.target_entity) * 0.22
        plausibility = _clamp(
            (0.58 * candidate.seed_quality) + relation_bonus + explanation_bonus + self.plausibility_bias - paraphrase_penalty
        )
        typicality = _clamp(
            (0.72 * candidate.seed_quality) + self.typicality_bias - (0.18 if candidate.relation == "isA" else 0.0)
        )
        return ScoredCandidate(
            candidate=candidate,
            plausibility_score=plausibility,
            typicality_score=typicality,
            kept=plausibility > 0.5 and typicality >= 0.35,
        )


def score_candidates(
    candidates: tuple[KnowledgeCandidate, ...], annotations: tuple[Annotation, ...]
) -> tuple[ScoredCandidate, ...]:
    classifier = CriticClassifier.train(annotations)
    return tuple(classifier.score(candidate) for candidate in candidates)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))