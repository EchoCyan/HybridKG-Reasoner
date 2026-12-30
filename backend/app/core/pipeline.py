"""Unified HybridKG-Reasoner pipeline orchestrating all 5 modules with full ablation control."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import FewShotFeatureCalibrator
from .contrastive_rag import ContrastivePathReranker
from .encoder import EntityLinker, SemanticEncoder
from .graph import KnowledgeGraph
from .llm_reasoner import LLMReasonerAndHallucinationGuard
from .search import HybridPathSearcher, ReasoningPath, SearchParams


@dataclass
class InferenceConfig:
    search_mode: str = "hybrid"  # "bfs" | "dense_rag" | "astar" | "mcts" | "hybrid"
    use_calibration: bool = True
    use_ga_params: bool = True
    use_contrastive_rag: bool = True
    use_hallucination_guard: bool = True
    llm_mode: str = "grounded_symbolic"  # "grounded_symbolic" | "local_llm" | "openai_api"
    max_hops: int = 3
    top_k: int = 12


DEFAULT_PARAMS = SearchParams(
    w_hop=0.25,
    w_rel=0.75,
    w_heur=0.60,
    c_puct=1.40,
    alpha_cal=0.40,
    gamma_contrast=0.50,
    beta_path=0.65,
    theta_abstain=0.42,
)


class HybridKGReasonerPipeline:
    """Complete Knowledge Graph Multi-Hop Reasoning & Hallucination Suppression engine."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        encoder: SemanticEncoder,
        llm_guard: LLMReasonerAndHallucinationGuard | None = None,
        cache_prefix: str | None = None,
    ) -> None:
        self.kg = kg
        self.encoder = encoder
        self.llm_guard = llm_guard or LLMReasonerAndHallucinationGuard()
        self.cache_prefix = cache_prefix or kg.name.lower().replace(" ", "_")

        # 1. Encode entities, relations, and triples (for Dense-RAG baseline)
        ent_texts = [
            f"{e} ({kg.entity_types[e]}): {kg.entity_descriptions[e]}"
            if e in kg.entity_descriptions and kg.entity_descriptions[e]
            else (f"{e} ({kg.entity_types[e]})" if e in kg.entity_types else e)
            for e in kg.entities
        ]
        rel_texts = [encoder.relation_to_phrase(r) for r in kg.relations]
        triple_texts = [
            f"{t.head} {encoder.relation_to_phrase(t.relation)} {t.tail}" for t in kg.triples
        ]

        self.raw_entity_embs = encoder.encode_cached_corpus(
            f"{self.cache_prefix}_entities", ent_texts
        )
        self.raw_relation_embs = encoder.encode_cached_corpus(
            f"{self.cache_prefix}_relations", rel_texts
        )
        self.triple_embs = encoder.encode_cached_corpus(
            f"{self.cache_prefix}_triples", triple_texts
        )

        # 2. Few-shot feature calibration
        self.calibrator = FewShotFeatureCalibrator()
        self.cal_entity_embs, self.cal_relation_embs = self.calibrator.fit_transform(
            kg, self.raw_entity_embs, self.raw_relation_embs
        )

        # 3. Entity linker (uses raw embeddings for lexical + dense matching)
        self.linker = EntityLinker(kg.entities, self.raw_entity_embs, encoder)

        # 4. Searchers (calibrated & uncalibrated views sharing triple index)
        self.searcher_cal = HybridPathSearcher(
            kg, self.cal_entity_embs, self.cal_relation_embs, self.triple_embs
        )
        self.searcher_raw = HybridPathSearcher(
            kg, self.raw_entity_embs, self.raw_relation_embs, self.triple_embs
        )

        # 5. Contrastive path reranker & GA-tuned parameters
        emb_dim = int(self.raw_entity_embs.shape[1]) if len(self.raw_entity_embs) else 384
        self.reranker = ContrastivePathReranker(emb_dim=emb_dim)
        self.ga_params: SearchParams = SearchParams(**DEFAULT_PARAMS.__dict__)
        self.ga_history: list[dict[str, Any]] = []

    def load_artifacts(self, artifact_dir: str | Path) -> None:
        """Load pre-trained contrastive reranker weights and GA-optimized parameters."""
        ad = Path(artifact_dir)
        reranker_path = ad / f"{self.cache_prefix}_reranker.pt"
        ga_path = ad / f"{self.cache_prefix}_ga_params.json"
        if reranker_path.exists():
            self.reranker.load(reranker_path)
        if ga_path.exists():
            data = json.loads(ga_path.read_text(encoding="utf-8"))
            if "best_params" in data:
                bp = data["best_params"]
                self.ga_params = SearchParams(**bp)
                self.cal_entity_embs = self.calibrator.recalibrate_with_alpha(
                    self.kg, self.ga_params.alpha_cal
                )
                self.searcher_cal.update_embeddings(
                    self.cal_entity_embs, self.cal_relation_embs, self.triple_embs
                )
            self.ga_history = data.get("history", [])

    def save_artifacts(self, artifact_dir: str | Path) -> None:
        ad = Path(artifact_dir)
        ad.mkdir(parents=True, exist_ok=True)
        self.reranker.save(ad / f"{self.cache_prefix}_reranker.pt")
        (ad / f"{self.cache_prefix}_ga_params.json").write_text(
            json.dumps(
                {
                    "best_params": self.ga_params.to_dict(),
                    "history": self.ga_history,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def infer(
        self,
        question: str,
        config: InferenceConfig | None = None,
        params_override: SearchParams | None = None,
        seed_entities: list[str] | None = None,
        api_override: dict[str, str] | None = None,
        include_subgraph: bool = True,
    ) -> dict[str, Any]:
        """Run end-to-end reasoning with full traceability and hallucination audit."""
        t0 = time.perf_counter()
        cfg = config or InferenceConfig()
        params = (
            params_override
            if params_override is not None
            else (self.ga_params if cfg.use_ga_params else DEFAULT_PARAMS)
        )

        # Step 1: Query encoding & entity linking
        q_vec = self.encoder.encode([question])[0]
        q_ent_vec = self.calibrator.calibrate_query(q_vec) if cfg.use_calibration else q_vec

        if seed_entities:
            linked = [(e, 1.0) for e in seed_entities if e in self.kg.entity_to_id]
        else:
            linked = self.linker.link(question, top_k=3)

        start_ents = [e for e, _ in linked]
        linked_score = linked[0][1] if linked else 0.0

        # Step 2: Graph / RAG path search
        searcher = self.searcher_cal if cfg.use_calibration else self.searcher_raw
        if not start_ents and cfg.search_mode != "dense_rag":
            # Fallback to dense retrieval only to check if anything matches at all
            search_res = searcher.search_dense_rag([], q_vec, top_k=cfg.top_k)
        else:
            search_res = searcher.search(
                mode=cfg.search_mode,
                start_entities=start_ents,
                q_vec=q_vec,
                q_ent_vec=q_ent_vec,
                params=params,
                max_hops=cfg.max_hops,
                top_k=max(cfg.top_k, 18),
            )

        paths: list[ReasoningPath] = search_res.paths
        contrastive_margin = 0.0

        # Step 3: Contrastive Retrieval-Augmented Reranking
        if cfg.use_contrastive_rag and paths:
            ent_embs = self.cal_entity_embs if cfg.use_calibration else self.raw_entity_embs
            rel_embs = self.cal_relation_embs if cfg.use_calibration else self.raw_relation_embs
            paths, contrastive_margin, _ = self.reranker.rerank(
                self.kg,
                self.encoder,
                question=question,
                paths=paths,
                q_vec=q_vec,
                q_ent_vec=q_ent_vec,
                entity_embs=ent_embs,
                relation_embs=rel_embs,
                gamma_contrast=params.gamma_contrast,
            )
        elif paths:
            # Map raw search scores smoothly into [0,1] for consistent confidence calibration
            for p in paths:
                p.final_score = float(1.0 / (1.0 + np.exp(-3.2 * (p.search_score - 0.35))))
            paths.sort(key=lambda p: -p.final_score)
            if len(paths) > 1:
                contrastive_margin = max(0.0, paths[0].final_score - paths[1].final_score)
            else:
                contrastive_margin = paths[0].final_score

        paths = paths[: cfg.top_k]

        # Step 4: Hallucination Suppression Gate & LLM Answer Synthesis
        audit = self.llm_guard.evaluate_evidence_and_guard(
            paths=paths,
            contrastive_margin=contrastive_margin,
            theta_abstain=params.theta_abstain,
            use_hallucination_guard=cfg.use_hallucination_guard,
            linked_entity_score=linked_score,
        )

        gen = self.llm_guard.generate_answer(
            question=question,
            paths=paths,
            audit=audit,
            language=self.kg.language,
            llm_mode=cfg.llm_mode,
            api_override=api_override,
        )

        # Step 5: Build highlighted subgraph for interactive visualization
        subgraph = None
        if include_subgraph:
            hl_edges = []
            for p in paths[:3]:
                hl_edges.extend(p.edges)
            centers = list(start_ents) + [p.end_entity for p in paths[:3]]
            subgraph = self.kg.extract_local_subgraph(
                center_entities=centers,
                highlight_edges=hl_edges,
                max_nodes=50,
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "question": question,
            "dataset": self.kg.name,
            "linked_entities": [{"entity": e, "score": round(s, 4)} for e, s in linked],
            "answer_entities": gen["answer_entities"],
            "answer_text": gen["answer_text"],
            "backend_used": gen["backend_used"],
            "paths": [p.to_dict() for p in paths[:8]],
            "hallucination_audit": audit.to_dict(),
            "search_stats": {
                "mode": cfg.search_mode,
                "expanded_nodes": search_res.expanded_nodes,
                "explored_edges": search_res.explored_edges,
                "search_latency_ms": round(search_res.latency_ms, 2),
                "total_latency_ms": round(total_ms, 2),
                "search_trace": search_res.search_trace[:20],
            },
            "config_used": {
                "search_mode": cfg.search_mode,
                "use_calibration": cfg.use_calibration,
                "use_ga_params": cfg.use_ga_params,
                "use_contrastive_rag": cfg.use_contrastive_rag,
                "use_hallucination_guard": cfg.use_hallucination_guard,
                "llm_mode": cfg.llm_mode,
                "params": params.to_dict(),
            },
            "subgraph": subgraph,
        }
