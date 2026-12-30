"""FastAPI Backend for HybridKG-Reasoner interactive system & ablation showcase."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .core.encoder import SemanticEncoder
from .core.graph import KnowledgeGraph
from .core.llm_reasoner import LLMReasonerAndHallucinationGuard
from .core.pipeline import HybridKGReasonerPipeline, InferenceConfig
from .data.build_datasets import DATA_DIR

load_dotenv()

ARTIFACT_DIR = DATA_DIR / "artifacts"
EXP_RESULTS_PATH = DATA_DIR / "experiments" / "results.json"


class AppState:
    encoder: SemanticEncoder | None = None
    llm_guard: LLMReasonerAndHallucinationGuard | None = None
    pipelines: dict[str, HybridKGReasonerPipeline] = {}
    qa_samples: dict[str, dict[str, Any]] = {}


state = AppState()


def _load_dataset_pipeline(key: str) -> None:
    ds_dir = DATA_DIR / key
    kg_path = ds_dir / "kg.json"
    qa_path = ds_dir / "qa_benchmark.json"
    if not kg_path.exists():
        return
    kg = KnowledgeGraph.load_json(kg_path)
    assert state.encoder is not None
    pipe = HybridKGReasonerPipeline(
        kg=kg,
        encoder=state.encoder,
        llm_guard=state.llm_guard,
        cache_prefix=key,
    )
    pipe.load_artifacts(ARTIFACT_DIR)
    state.pipelines[key] = pipe
    if qa_path.exists():
        state.qa_samples[key] = json.loads(qa_path.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    emb_model = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    state.encoder = SemanticEncoder(model_name=emb_model, cache_dir=DATA_DIR / "cache")
    state.llm_guard = LLMReasonerAndHallucinationGuard()
    for key in ("ai_scikg_zh", "webqsp_freebase"):
        _load_dataset_pipeline(key)
    yield


app = FastAPI(
    title="HybridKG-Reasoner API",
    description="融合启发式搜索(A*/MCTS)、遗传算法优化、小样本特征校准与对比式RAG的知识图谱多跳推理与幻觉抑制系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class APIConfig(BaseModel):
    api_base: str | None = None
    api_key: str | None = None
    api_model: str | None = None


class ReasonRequest(BaseModel):
    dataset: str = Field(default="ai_scikg_zh")
    question: str = Field(..., min_length=1)
    search_mode: str = Field(default="hybrid")
    use_calibration: bool = Field(default=True)
    use_ga_params: bool = Field(default=True)
    use_contrastive_rag: bool = Field(default=True)
    use_hallucination_guard: bool = Field(default=True)
    llm_mode: str = Field(default="grounded_symbolic")
    max_hops: int = Field(default=3, ge=1, le=4)
    top_k: int = Field(default=8, ge=1, le=20)
    api_config: APIConfig | None = None


class CompareRequest(BaseModel):
    dataset: str = Field(default="ai_scikg_zh")
    question: str = Field(..., min_length=1)
    baseline_mode: str = Field(default="dense_rag")
    llm_mode: str = Field(default="grounded_symbolic")
    api_config: APIConfig | None = None


def _get_pipeline(dataset: str) -> HybridKGReasonerPipeline:
    pipe = state.pipelines.get(dataset)
    if pipe is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset}' not loaded. Available: {list(state.pipelines.keys())}",
        )
    return pipe


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "embedding_model": state.encoder.model_name if state.encoder else None,
        "local_llm_model": state.llm_guard.local_model_name if state.llm_guard else None,
        "loaded_datasets": list(state.pipelines.keys()),
        "experiments_ready": EXP_RESULTS_PATH.exists(),
    }


@app.get("/api/datasets")
def list_datasets() -> dict[str, Any]:
    items = []
    for key, pipe in state.pipelines.items():
        qa = state.qa_samples.get(key, {})
        test_items = qa.get("test", [])
        # Select representative quick-demo presets across 1-hop, 2-hop, 3-hop, long-tail, unanswerable
        presets: list[dict[str, Any]] = []
        for cat in ("1-hop", "2-hop", "3-hop", "unanswerable"):
            cat_items = [x for x in test_items if x.get("category") == cat]
            for sample in cat_items[:3]:
                presets.append(
                    {
                        "id": sample["id"],
                        "question": sample["question"],
                        "category": sample["category"],
                        "hops": sample["hops"],
                        "answerable": sample["answerable"],
                        "is_long_tail": sample.get("is_long_tail", False),
                        "expected_answers": sample.get("answers", []),
                    }
                )
        items.append(
            {
                "key": key,
                "name": pipe.kg.name,
                "language": pipe.kg.language,
                "stats": pipe.kg.get_degree_stats(),
                "ga_params": pipe.ga_params.to_dict(),
                "reranker_trained": pipe.reranker.is_trained,
                "presets": presets,
            }
        )
    return {"datasets": items}


@app.get("/api/graph/overview")
def graph_overview(
    dataset: str = Query(default="ai_scikg_zh"),
    max_nodes: int = Query(default=80, ge=15, le=180),
) -> dict[str, Any]:
    pipe = _get_pipeline(dataset)
    # Pick top-degree hubs + representative long-tail nodes for balanced visualization
    sorted_ents = sorted(pipe.kg.entities, key=lambda e: -pipe.kg.entity_degree.get(e, 0))
    centers = sorted_ents[: max(12, max_nodes // 3)]
    sub = pipe.kg.extract_local_subgraph(center_entities=centers, max_nodes=max_nodes)
    return {
        "dataset": pipe.kg.name,
        "stats": pipe.kg.get_degree_stats(),
        "subgraph": sub,
    }


@app.post("/api/reason")
def reason(req: ReasonRequest) -> dict[str, Any]:
    pipe = _get_pipeline(req.dataset)
    cfg = InferenceConfig(
        search_mode=req.search_mode,
        use_calibration=req.use_calibration,
        use_ga_params=req.use_ga_params,
        use_contrastive_rag=req.use_contrastive_rag,
        use_hallucination_guard=req.use_hallucination_guard,
        llm_mode=req.llm_mode,
        max_hops=req.max_hops,
        top_k=req.top_k,
    )
    api_override = req.api_config.model_dump(exclude_none=True) if req.api_config else None
    return pipe.infer(
        question=req.question,
        config=cfg,
        api_override=api_override,
        include_subgraph=True,
    )


@app.post("/api/compare")
def compare(req: CompareRequest) -> dict[str, Any]:
    """Run Baseline vs Full HybridKG-Reasoner side-by-side on the same query."""
    pipe = _get_pipeline(req.dataset)
    api_override = req.api_config.model_dump(exclude_none=True) if req.api_config else None

    baseline_cfg = InferenceConfig(
        search_mode=req.baseline_mode,
        use_calibration=False,
        use_ga_params=False,
        use_contrastive_rag=False,
        use_hallucination_guard=False,
        llm_mode=req.llm_mode,
        max_hops=3,
        top_k=6,
    )
    full_cfg = InferenceConfig(
        search_mode="hybrid",
        use_calibration=True,
        use_ga_params=True,
        use_contrastive_rag=True,
        use_hallucination_guard=True,
        llm_mode=req.llm_mode,
        max_hops=3,
        top_k=6,
    )

    base_out = pipe.infer(
        question=req.question,
        config=baseline_cfg,
        api_override=api_override,
        include_subgraph=False,
    )
    full_out = pipe.infer(
        question=req.question,
        config=full_cfg,
        api_override=api_override,
        include_subgraph=True,
    )
    return {
        "question": req.question,
        "dataset": pipe.kg.name,
        "baseline": base_out,
        "hybrid_full": full_out,
    }


@app.get("/api/experiments")
def get_experiments() -> dict[str, Any]:
    if not EXP_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Experiment results not yet generated. Run backend/scripts/run_experiments.py.",
        )
    return json.loads(EXP_RESULTS_PATH.read_text(encoding="utf-8"))
