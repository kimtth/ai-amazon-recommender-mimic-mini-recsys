# Architecture: COSMO Mimic Mini RecSys

## Goal

This repository implements a compact, executable mimic of the COSMO system pattern:

- user behavior mining
- LLM commonsense generation
- multi-stage filtering and critic scoring
- KG materialization
- feature/cache serving
- downstream recommendation

The objective is architectural faithfulness at small scale, not model parity with production Amazon COSMO.

## End-to-End Workflow

### Stage 1: Behavior Data Creation and Pruning

Module: [cosmo_mimic/ingestion/data.py](cosmo_mimic/ingestion/data.py)

Inputs:

- synthetic product catalog
- synthetic behavior pairs with two types: `query_purchase`, `co_purchase`

Processing:

- prune low-signal query-purchase pairs with click/purchase thresholds
- prune noisy co-purchase pairs via category compatibility and purchase-rate checks

Outputs:

- `behavior_raw.jsonl`
- `behavior_pruned.jsonl`

Why this design:

- mirrors COSMO's sampling and denoising before LLM invocation
- keeps noise rejection visible and testable early in the pipeline

### Stage 2: LLM Candidate Generation

Modules: [cosmo_mimic/generation/prompts.py](cosmo_mimic/generation/prompts.py), [cosmo_mimic/generation/providers.py](cosmo_mimic/generation/providers.py), [cosmo_mimic/generation/scripted_trace.py](cosmo_mimic/generation/scripted_trace.py), [cosmo_mimic/generation/candidates.py](cosmo_mimic/generation/candidates.py)

Inputs:

- pruned behavior pairs
- product context
- relation set prompts

LLM providers:

- `scripted`: deterministic replay for stable demo output
- `azure-entra`: Azure OpenAI chat completions with Microsoft Entra ID token auth, intended for deployments such as `gpt-5.4-mini`
- `openai`: live OpenAI-compatible API mode

Prompt behavior:

- starts with seed relation family (`usedFor`, `capableOf`, `isA`, `cause`)
- also supports canonicalized relation labels (`used_for_event`, `used_for_audience`, `used_with`, `xWant`, ...)

Outputs:

- `llm_candidates_raw.jsonl`

Why this design:

- keeps LLM behind a provider interface so generation logic is swappable
- preserves reproducibility by default while still allowing real LLM runs
- supports Azure environments where API key authentication is disabled

### Stage 3: Rule-Based and Similarity Filtering

Module: [cosmo_mimic/curation/filters.py](cosmo_mimic/curation/filters.py)

Rule filtering removes:

- generic/circular targets (`same reason`, `people like it`, ...)
- low-information explanations
- exact/near-duplicate assertions
- trivial `isA` restatements

Similarity filtering removes:

- query/product paraphrase-like assertions via cosine over token vectors

Outputs:

- `llm_candidates_rule_filtered.jsonl`
- `llm_candidates_similarity_filtered.jsonl`

Why this design:

- the referenced COSMO narrative emphasizes filtration as core leverage; this stage is explicit and traceable

### Stage 4: Human Annotation Mimic and Critic Classifier

Modules: [cosmo_mimic/curation/annotation.py](cosmo_mimic/curation/annotation.py), [cosmo_mimic/curation/classifier.py](cosmo_mimic/curation/classifier.py)

Annotation mimic labels each candidate on:

- completeness
- relevance
- informativeness
- plausibility
- typicality

Critic classifier:

- consumes annotation-derived signal
- computes plausibility/typicality scores
- keeps candidates with `plausibility > 0.5` and typicality floor

Outputs:

- `human_annotations.jsonl`
- `critic_scored_candidates.jsonl`

Why this design:

- preserves COSMO's human-in-the-loop + classifier generalization concept
- makes thresholding behavior visible in artifacts

### Stage 5: Knowledge Graph Build

Module: [cosmo_mimic/knowledge/graph.py](cosmo_mimic/knowledge/graph.py)

Processing:

- transform accepted scored candidates into triples
- compute summary (node/edge counts and relation distribution)

Outputs:

- `knowledge_graph.json`

Why this design:

- keeps KG as a first-class artifact, not hidden inside ranker state

### Stage 6: Serving Layer (Feature Store + Async Cache)

Module: [cosmo_mimic/serving/feature_store.py](cosmo_mimic/serving/feature_store.py)

Feature store:

- query-keyed triple features
- product-keyed triple features
- navigation-like target expansions

Cache behavior:

- preloads high-frequency queries
- records misses and batch-refreshes from feature store

Outputs:

- `feature_store.json`
- `cache_store.json`

Why this design:

- follows COSMO serving narrative (feature transformation + cache-first response path)

### Stage 7: Recommendation

Module: [cosmo_mimic/serving/recommender.py](cosmo_mimic/serving/recommender.py)

Scoring helper: [cosmo_mimic/serving/scoring.py](cosmo_mimic/serving/scoring.py)

Scoring blends:

- lexical relevance (`cosine_text`)
- KG evidence score (direct behavior triples preferred)
- popularity prior

Important behavior choices:

- indirect KG contribution is capped for products without direct query-linked triples
- stop words removed from overlap terms to avoid false KG boosts
- evidence display is relation-aware and product-aware

Outputs:

- CLI output
- `recommendations.json`

Why this design:

- keeps semantic gap use case visible: intent triples can outrank raw keyword overlap

## Pipeline Orchestration

Module: [cosmo_mimic/workflow/pipeline.py](cosmo_mimic/workflow/pipeline.py)

Responsibilities:

- executes all stages in deterministic order
- delegates stage artifact writing/loading to [cosmo_mimic/workflow/artifacts.py](cosmo_mimic/workflow/artifacts.py)
- emits `run_summary.json` with counts and top recommendation
- includes `interim_steps` in `run_summary.json`, mapping each stage to record count and primary artifact
- supports reload path (`load_recommender`) for serve-only command

CLI entry:

- [cosmo_mimic/cli.py](cosmo_mimic/cli.py)
- [main.py](main.py) delegates to CLI main

## Package Layout (Refactored)

The package is now organized by workflow stage to make usage and relations explicit:

- [cosmo_mimic/core](cosmo_mimic/core): shared models, text utilities, JSON/JSONL storage helpers
- [cosmo_mimic/ingestion](cosmo_mimic/ingestion): catalog and behavior-pair construction/pruning
- [cosmo_mimic/generation](cosmo_mimic/generation): prompt schemas, LLM providers, candidate generation
- [cosmo_mimic/curation](cosmo_mimic/curation): rule/similarity filtering, annotation mimic, critic scoring
- [cosmo_mimic/knowledge](cosmo_mimic/knowledge): KG triple construction and summary
- [cosmo_mimic/serving](cosmo_mimic/serving): feature store, cache, scoring, recommendation logic
- [cosmo_mimic/workflow](cosmo_mimic/workflow): end-to-end orchestration and artifact I/O helpers

Dependency direction is intentionally one-way from early stages to later stages, with [cosmo_mimic/core](cosmo_mimic/core) as shared infrastructure.

## Technical Decisions and Justification

1. Scripted LLM default with live LLM option
Reason:
- reproducible e2e verification in local/offline contexts
- still demonstrates genuine LLM integration boundary

Azure live mode uses Microsoft Entra ID instead of an API key:

```powershell
az login
$env:AZURE_OPENAI_ENDPOINT="https://<your-endpoint>.cognitiveservices.azure.com/"
$env:AZURE_OPENAI_DEPLOYMENT="<your-deployment-model-name>"  
$env:AZURE_OPENAI_API_VERSION="<your-api-version>"
uv run python main.py demo --llm azure-entra --query "shoes for pregnant women" --top 5 --output artifacts
```

Implementation detail: [cosmo_mimic/generation/providers.py](cosmo_mimic/generation/providers.py) creates an `AzureOpenAI` client with `DefaultAzureCredential` and `get_bearer_token_provider` for the `https://cognitiveservices.azure.com/.default` scope.

2. JSON/JSONL stage artifacts
Reason:
- makes every transformation inspectable
- supports auditability and quick debugging

3. Explicit pruning and filtering modules
Reason:
- separation of concerns
- aligns with COSMO's "generation is noisy, filtration is essential" premise

4. Annotation and critic as separate steps
Reason:
- captures human-feedback-to-classifier workflow
- allows threshold experimentation without touching generation logic

5. Serving decomposition (feature store + cache)
Reason:
- preserves online/offline serving mental model
- enables realistic "build once, recommend many" flow

6. Conservative, interpretable scoring
Reason:
- easier to explain ranking outcomes in a demo
- avoids opaque model behavior when validating system design

7. Fixture data split from provider code
Reason:
- keeps [cosmo_mimic/generation/providers.py](cosmo_mimic/generation/providers.py) focused on provider interfaces
- makes [cosmo_mimic/generation/scripted_trace.py](cosmo_mimic/generation/scripted_trace.py) easy to replace with different reproducible LLM traces

8. Scoring split from recommender orchestration
Reason:
- keeps [cosmo_mimic/serving/recommender.py](cosmo_mimic/serving/recommender.py) focused on serving flow
- makes scoring weights and KG evidence rules explicit in [cosmo_mimic/serving/scoring.py](cosmo_mimic/serving/scoring.py)

## Gap Between Actual COSMO and This Demo

Scale gap:

- COSMO: millions of behavior pairs, millions of KG edges
- Demo: tiny synthetic dataset

Model gap:

- COSMO: large internal LLM generation + instruction-tuned COSMO-LM
- Demo: scripted provider by default, optional Azure OpenAI Entra-authenticated endpoint or external OpenAI-compatible endpoint

Annotation gap:

- COSMO: substantial human annotation operations and quality-control process
- Demo: deterministic annotation heuristic mimic

Classifier gap:

- COSMO: trained high-capacity critic models (e.g., DeBERTa family)
- Demo: lightweight score function and threshold logic

Serving gap:

- COSMO: production infrastructure with strict latency/cost constraints
- Demo: local in-memory serving abstraction with artifact serialization

Downstream gap:

- COSMO: integrated into large search/relevance/navigation systems
- Demo: standalone recommender CLI

Why this gap is acceptable for this repository:

- preserves architectural intent and interfaces end to end
- keeps pipeline runnable on a laptop with no proprietary data
- provides a practical base for extension toward real data/models

## Verification Definition (For This Repo)

Verification is successful when:

1. Full pipeline command runs and writes all artifacts.
2. `run_summary.json` reports stage counts through KG and serving.
3. Recommender command works from built artifacts.
4. Semantic-gap query (`shoes for pregnant women`) ranks slip-resistant shoe first with intent evidence.

Reference commands:

```powershell
uv run python main.py demo --query "shoes for pregnant women" --top 5 --output artifacts
uv run python main.py recommend "how to decorate a home" --top 3 --output artifacts
uv run python main.py recommend "camera protection" --top 3 --output artifacts
```

## Sample Input/Output for Security-Constrained Review

If you cannot run the application in your environment, use these fixed examples to understand expected behavior.

### Sample A: Full Pipeline Demo

Input:

```powershell
uv run python main.py demo --query "shoes for pregnant women" --top 3 --output artifacts --json
```

Output excerpt:

```json
{
	"summary": {
		"llm_provider": "scripted-llm-trace",
		"raw_behavior_pairs": 6,
		"pruned_behavior_pairs": 5,
		"raw_llm_candidates": 20,
		"after_rule_filter": 10,
		"after_similarity_filter": 10,
		"human_annotation_mimic_samples": 10,
		"critic_kept_candidates": 10,
		"knowledge_graph": {
			"nodes": 19,
			"edges": 10,
			"relations": {
				"capableOf": 2,
				"used_for_audience": 1,
				"used_for_event": 4,
				"used_for_function": 1,
				"used_with": 1,
				"xWant": 1
			}
		},
		"top_recommendation": "shoe-slip-001"
	}
}
```

What this indicates:

- Candidate reduction path is active (20 to 10).
- Critic thresholding is active (`plausibility > 0.5`).
- KG is built and non-empty (19 nodes, 10 edges).

### Sample B: Recommendation from Artifacts

Input:

```powershell
uv run python main.py recommend "how to decorate a home" --top 2 --output artifacts
```

Expected CLI-style output example:

```text
Query: how to decorate a home
Cache: hit
1. Textured Decorative Pillow Cover [pillow-cover-009] score=0.706 kg=0.897 lexical=0.250
2. Gallery Grid Wall Art Set [wall-art-008] score=0.696 kg=0.897 lexical=0.230
```

What this indicates:

- Serving is reading built feature/cache artifacts.
- Query-level KG features are affecting ranking (`kg` dominates lexical).

### Sample C: Semantic-Gap Evidence

From [artifacts/recommendations.json](artifacts/recommendations.json), expected top-item evidence for `shoes for pregnant women` includes:

```json
[
	{
		"relation": "xWant",
		"source_entity": "pregnant women",
		"target_entity": "stable footing"
	},
	{
		"relation": "used_for_audience",
		"source_entity": "slip-resistant shoe",
		"target_entity": "pregnant women"
	}
]
```

Why this matters:

- It demonstrates intent bridging: product relevance can be explained even when keywords do not overlap directly.
