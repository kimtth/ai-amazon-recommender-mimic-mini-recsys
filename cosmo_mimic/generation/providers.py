from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from ..core.models import BehaviorPair, KnowledgeCandidate, Product
from .prompts import build_generation_prompt
from .scripted_trace import SCRIPTED_RESPONSES


class CandidateLLM(Protocol):
    provider_name: str

    def generate(
        self, pair: BehaviorPair, products: tuple[Product, ...], relation_set: tuple[str, ...]
    ) -> tuple[KnowledgeCandidate, ...]:
        ...


def make_llm(provider: str) -> CandidateLLM:
    if provider == "scripted":
        return ScriptedTraceLLM()
    if provider == "openai":
        return OpenAICompatibleLLM.from_env()
    if provider == "azure-entra":
        return AzureEntraLLM.from_env()
    raise ValueError(f"Unknown LLM provider: {provider}")


@dataclass(frozen=True)
class ScriptedTraceLLM:
    provider_name: str = "scripted-llm-trace"

    def generate(
        self, pair: BehaviorPair, products: tuple[Product, ...], relation_set: tuple[str, ...]
    ) -> tuple[KnowledgeCandidate, ...]:
        _ = build_generation_prompt(pair, products, relation_set)
        return tuple(
            _candidate(
                pair=pair,
                index=index,
                provider=self.provider_name,
                relation_set=relation_set,
                source=row[0],
                relation=row[1],
                target=row[2],
                explanation=row[3],
                quality=row[4],
            )
            for index, row in enumerate(SCRIPTED_RESPONSES[pair.id], start=1)
        )


@dataclass(frozen=True)
class OpenAICompatibleLLM:
    model: str
    base_url: str
    api_key: str
    provider_name: str = "openai-compatible"

    @classmethod
    def from_env(cls) -> "OpenAICompatibleLLM":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY for live LLM mode.")
        model = os.environ.get("OPENAI_MODEL")
        if not model:
            raise RuntimeError("Set OPENAI_MODEL for --llm openai.")
        return cls(
            model=model,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"),
            api_key=api_key,
        )

    def generate(
        self, pair: BehaviorPair, products: tuple[Product, ...], relation_set: tuple[str, ...]
    ) -> tuple[KnowledgeCandidate, ...]:
        request = urllib.request.Request(
            self.base_url,
            data=json.dumps(
                {
                    "model": self.model,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": "Return only a JSON array."},
                        {"role": "user", "content": build_generation_prompt(pair, products, relation_set)},
                    ],
                }
            ).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        rows = _parse_candidate_rows(payload["choices"][0]["message"]["content"])
        return tuple(
            _candidate(
                pair=pair,
                index=index,
                provider=f"{self.provider_name}:{self.model}",
                relation_set=relation_set,
                source=row["source_entity"],
                relation=row["relation"],
                target=row["target_entity"],
                explanation=row["explanation"],
                quality=float(row.get("confidence", 0.7)),
            )
            for index, row in enumerate(rows, start=1)
        )


@dataclass(frozen=True)
class AzureEntraLLM:
    endpoint: str
    deployment: str
    api_version: str
    scope: str
    max_completion_tokens: int
    provider_name: str

    @classmethod
    def from_env(cls) -> "AzureEntraLLM":
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        if not endpoint:
            raise RuntimeError("Set AZURE_OPENAI_ENDPOINT for --llm azure-entra.")
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        if not deployment:
            raise RuntimeError("Set AZURE_OPENAI_DEPLOYMENT for --llm azure-entra.")
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION")
        if not api_version:
            raise RuntimeError("Set AZURE_OPENAI_API_VERSION for --llm azure-entra.")
        scope = os.environ.get("AZURE_OPENAI_SCOPE", "https://cognitiveservices.azure.com/.default")
        max_completion_tokens = int(os.environ.get("AZURE_OPENAI_MAX_COMPLETION_TOKENS", "16384"))
        return cls(
            endpoint=endpoint,
            deployment=deployment,
            api_version=api_version,
            scope=scope,
            max_completion_tokens=max_completion_tokens,
            provider_name=f"azure-entra:{deployment}",
        )

    def generate(
        self, pair: BehaviorPair, products: tuple[Product, ...], relation_set: tuple[str, ...]
    ) -> tuple[KnowledgeCandidate, ...]:
        try:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            from openai import AzureOpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai and azure-identity to use --llm azure-entra.") from exc

        token_provider = get_bearer_token_provider(DefaultAzureCredential(), self.scope)
        client = AzureOpenAI(
            api_version=self.api_version,
            azure_endpoint=self.endpoint,
            azure_ad_token_provider=token_provider,
        )
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Return only a JSON array."},
                {"role": "user", "content": build_generation_prompt(pair, products, relation_set)},
            ],
            max_completion_tokens=self.max_completion_tokens,
            model=self.deployment,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise RuntimeError("Azure OpenAI returned an empty or non-text response.")
        rows = _parse_candidate_rows(content)
        return tuple(
            _candidate(
                pair=pair,
                index=index,
                provider=self.provider_name,
                relation_set=relation_set,
                source=row["source_entity"],
                relation=row["relation"],
                target=row["target_entity"],
                explanation=row["explanation"],
                quality=float(row.get("confidence", 0.7)),
            )
            for index, row in enumerate(rows, start=1)
        )


def _parse_candidate_rows(content: str) -> list[dict[str, Any]]:
    try:
        rows = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("[")
        end = content.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise
        rows = json.loads(content[start : end + 1])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RuntimeError("LLM response must be a JSON array of candidate objects.")
    return rows


def _candidate(
    pair: BehaviorPair,
    index: int,
    provider: str,
    relation_set: tuple[str, ...],
    source: str,
    relation: str,
    target: str,
    explanation: str,
    quality: float,
) -> KnowledgeCandidate:
    return KnowledgeCandidate(
        id=f"{pair.id}-c{index:02d}",
        behavior_id=pair.id,
        kind=pair.kind,
        query=pair.query,
        product_ids=pair.product_ids,
        source_entity=source,
        relation=relation,
        target_entity=target,
        explanation=explanation,
        llm_provider=provider,
        prompt_relation_set=relation_set,
        raw_text=f"{source} | {relation} | {target} | {explanation}",
        seed_quality=quality,
    )