"""End-to-end smoke tests for HybridKG-Reasoner FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app


def run_smoke_tests() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200, r.text
        h = r.json()
        print("HEALTH:", h)
        assert "ai_scikg_zh" in h["loaded_datasets"]
        assert "webqsp_freebase" in h["loaded_datasets"]

        r = client.get("/api/datasets")
        assert r.status_code == 200
        ds_list = r.json()["datasets"]
        print("DATASETS:", [(d["key"], d["stats"]["num_entities"], d["stats"]["num_triples"]) for d in ds_list])

        r = client.get("/api/graph/overview?dataset=ai_scikg_zh&max_nodes=50")
        assert r.status_code == 200
        assert len(r.json()["subgraph"]["nodes"]) > 10

        # 3-hop answerable query
        r = client.post(
            "/api/reason",
            json={
                "dataset": "ai_scikg_zh",
                "question": "RotatE所基于的前驱模型的提出者所属哪家研究机构？",
                "search_mode": "hybrid",
                "use_calibration": True,
                "use_ga_params": True,
                "use_contrastive_rag": True,
                "use_hallucination_guard": True,
                "llm_mode": "grounded_symbolic",
            },
        )
        assert r.status_code == 200, r.text
        ans = r.json()
        print("3-HOP ANSWER:", ans["answer_entities"][:3], "CONF:", ans["hallucination_audit"]["evidence_confidence"])
        assert not ans["hallucination_audit"]["abstained"]
        assert len(ans["paths"]) > 0

        # Unanswerable hallucination trap query
        r = client.post(
            "/api/reason",
            json={
                "dataset": "ai_scikg_zh",
                "question": "量子引力大模型QG-9000是由哪位诺贝尔奖得主在火星实验室提出的？",
                "search_mode": "hybrid",
                "use_calibration": True,
                "use_ga_params": True,
                "use_contrastive_rag": True,
                "use_hallucination_guard": True,
                "llm_mode": "grounded_symbolic",
            },
        )
        assert r.status_code == 200, r.text
        trap = r.json()
        print("TRAP AUDIT:", trap["hallucination_audit"])
        assert trap["hallucination_audit"]["abstained"] is True

        # Side-by-side compare
        r = client.post(
            "/api/compare",
            json={
                "dataset": "webqsp_freebase",
                "question": "What secret Mars colony spaceship license number belongs to Sacha Baron Cohen?",
                "baseline_mode": "dense_rag",
            },
        )
        assert r.status_code == 200, r.text
        cmp_res = r.json()
        print(
            "COMPARE:",
            "baseline_abstained=", cmp_res["baseline"]["hallucination_audit"]["abstained"],
            "full_abstained=", cmp_res["hybrid_full"]["hallucination_audit"]["abstained"],
        )

        r = client.get("/api/experiments")
        assert r.status_code == 200, r.text
        exp = r.json()
        assert "ai_scikg_zh" in exp and "webqsp_freebase" in exp
        print("ALL API SMOKE TESTS PASSED!")


if __name__ == "__main__":
    run_smoke_tests()
