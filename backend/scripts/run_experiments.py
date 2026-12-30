"""End-to-end training, GA optimization, ablation evaluation, and figure generation script.

Runs REAL experiments on both AI-SciKG-ZH and WebQSP-Freebase benchmarks on GPU/CPU,
saves trained artifacts for the FastAPI backend, exports exact JSON metrics, and plots
publication-ready figures for the course paper and React dashboard.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.core.encoder import SemanticEncoder
from backend.app.core.genetic_optimizer import GeneticHyperOptimizer
from backend.app.core.graph import KnowledgeGraph
from backend.app.core.pipeline import DEFAULT_PARAMS, HybridKGReasonerPipeline, InferenceConfig
from backend.app.core.search import ReasoningPath, SearchParams
from backend.app.data.build_datasets import DATA_DIR, build_ai_scikg_zh, build_webqsp_benchmark


ARTIFACT_DIR = DATA_DIR / "artifacts"
EXP_DIR = DATA_DIR / "experiments"
FIG_DIR = ROOT / "paper" / "figures"


def _configure_matplotlib_fonts() -> None:
    """Configure matplotlib to use an available CJK-capable font or clean fallback."""
    from matplotlib import font_manager

    preferred = [
        "Source Han Sans SC",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [f for f in preferred if f in available]
    if not chosen:
        chosen = ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    print("Matplotlib font chain:", plt.rcParams["font.sans-serif"][:3])


def _extract_contrastive_training_samples(
    pipeline: HybridKGReasonerPipeline,
    train_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect positive/hard-negative path groups AND unanswerable trap paths from train_val."""
    samples: list[dict[str, Any]] = []
    trap_samples: list[dict[str, Any]] = []
    for item in train_items:
        q_vec = pipeline.encoder.encode([item["question"]])[0]
        q_ent_vec = pipeline.calibrator.calibrate_query(q_vec)
        seeds = [e for e in item["seed_entities"] if e in pipeline.kg.entity_to_id]
        if not seeds:
            seeds = [e for e, _ in pipeline.linker.link(item["question"], top_k=2)]

        if not item["answerable"]:
            if seeds:
                res_u = pipeline.searcher_cal.search_hybrid(
                    seeds, q_vec, q_ent_vec, DEFAULT_PARAMS, max_hops=3, top_k=6
                )
                if res_u.paths:
                    trap_samples.append(
                        {
                            "question": item["question"],
                            "q_vec": q_vec,
                            "q_ent_vec": q_ent_vec,
                            "paths": res_u.paths[:5],
                        }
                    )
            continue

        if not item["answers"] or not seeds:
            continue
        ans_set = {a.lower() for a in item["answers"]}

        res_h = pipeline.searcher_cal.search_hybrid(
            seeds, q_vec, q_ent_vec, DEFAULT_PARAMS, max_hops=3, top_k=30
        )
        res_b = pipeline.searcher_cal.search_bfs(
            seeds, q_vec, q_ent_vec, DEFAULT_PARAMS, max_hops=3, max_expansions=140, top_k=30
        )

        merged: dict[Any, ReasoningPath] = {}
        for p in res_h.paths + res_b.paths:
            sig = p.signature()
            if sig not in merged:
                merged[sig] = p

        pos_paths = [p for p in merged.values() if p.end_entity.lower() in ans_set]
        neg_paths = [p for p in merged.values() if p.end_entity.lower() not in ans_set]
        if not pos_paths or not neg_paths:
            continue

        pos_paths.sort(key=lambda p: (abs(p.hop_count - max(1, item["hops"])), -p.semantic_score))
        neg_paths.sort(key=lambda p: -p.search_score)
        samples.append(
            {
                "question": item["question"],
                "q_vec": q_vec,
                "q_ent_vec": q_ent_vec,
                "pos_path": pos_paths[0],
                "neg_paths": neg_paths[:8],
            }
        )
    return samples, trap_samples


def evaluate_dataset(
    pipeline: HybridKGReasonerPipeline,
    eval_items: list[dict[str, Any]],
    cfg: InferenceConfig,
    params_override: SearchParams | None = None,
) -> dict[str, Any]:
    """Evaluate a configuration on a benchmark split and return rich metrics."""
    hits1_list: list[float] = []
    hits3_list: list[float] = []
    mrr_list: list[float] = []
    f1_list: list[float] = []
    by_hop: dict[int, list[float]] = defaultdict(list)
    long_tail_hits1: list[float] = []

    unans_total = 0
    unans_hallucinated = 0
    ans_abstained = 0
    latencies: list[float] = []
    expanded_list: list[int] = []

    for item in eval_items:
        seeds = item.get("seed_entities") if item.get("seed_entities") else None
        out = pipeline.infer(
            question=item["question"],
            config=cfg,
            params_override=params_override,
            seed_entities=seeds,
            include_subgraph=False,
        )
        latencies.append(out["search_stats"]["total_latency_ms"])
        expanded_list.append(out["search_stats"]["expanded_nodes"])
        abstained = out["hallucination_audit"]["abstained"]
        preds = [a.lower() for a in out["answer_entities"]]

        if item["answerable"]:
            gt = {a.lower() for a in item["answers"]}
            if abstained or not preds:
                ans_abstained += 1
                h1, h3, mrr, f1 = 0.0, 0.0, 0.0, 0.0
            else:
                h1 = 1.0 if preds[0] in gt else 0.0
                h3 = 1.0 if any(p in gt for p in preds[:3]) else 0.0
                mrr = 0.0
                for rank, p in enumerate(preds[:10], start=1):
                    if p in gt:
                        mrr = 1.0 / rank
                        break
                # Entity-set F1 on top-k (k = min(len(gt)+1, 3))
                top_set = set(preds[: max(1, min(len(gt), 3))])
                inter = len(top_set & gt)
                prec = inter / len(top_set) if top_set else 0.0
                rec = inter / len(gt) if gt else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            hits1_list.append(h1)
            hits3_list.append(h3)
            mrr_list.append(mrr)
            f1_list.append(f1)
            by_hop[int(item["hops"])].append(h1)
            if item.get("is_long_tail"):
                long_tail_hits1.append(h1)
        else:
            unans_total += 1
            if not abstained and len(preds) > 0:
                unans_hallucinated += 1

    hits1 = float(np.mean(hits1_list)) if hits1_list else 0.0
    hits3 = float(np.mean(hits3_list)) if hits3_list else 0.0
    mrr = float(np.mean(mrr_list)) if mrr_list else 0.0
    f1 = float(np.mean(f1_list)) if f1_list else 0.0
    hr = (unans_hallucinated / unans_total) if unans_total > 0 else 0.0
    abstention_acc = 1.0 - hr
    # Harmonic Safe-F1 balancing answerable accuracy (Hits@1) & unanswerable safety (1 - HR)
    safe_f1 = (2 * hits1 * abstention_acc / (hits1 + abstention_acc)) if (hits1 + abstention_acc) > 0 else 0.0
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    avg_exp = float(np.mean(expanded_list)) if expanded_list else 0.0

    # Composite GA fitness
    norm_lat = min(1.0, avg_lat / 120.0)
    fitness = 0.50 * hits1 + 0.22 * f1 + 0.25 * abstention_acc - 0.03 * norm_lat

    return {
        "hits1": round(hits1, 4),
        "hits3": round(hits3, 4),
        "mrr": round(mrr, 4),
        "f1": round(f1, 4),
        "hop1_hits1": round(float(np.mean(by_hop[1])) if by_hop[1] else 0.0, 4),
        "hop2_hits1": round(float(np.mean(by_hop[2])) if by_hop[2] else 0.0, 4),
        "hop3_hits1": round(float(np.mean(by_hop[3])) if by_hop[3] else 0.0, 4),
        "long_tail_hits1": round(float(np.mean(long_tail_hits1)) if long_tail_hits1 else 0.0, 4),
        "hallucination_rate": round(hr, 4),
        "abstention_acc": round(abstention_acc, 4),
        "safe_f1": round(safe_f1, 4),
        "false_abstention_rate": round(ans_abstained / max(1, len(hits1_list)), 4),
        "avg_latency_ms": round(avg_lat, 2),
        "avg_expanded_nodes": round(avg_exp, 2),
        "fitness": round(fitness, 4),
    }


def run_benchmark_suite(
    dataset_key: str,
    kg: KnowledgeGraph,
    qa_data: dict[str, Any],
    encoder: SemanticEncoder,
    ga_pop: int = 12,
    ga_gens: int = 8,
) -> dict[str, Any]:
    print(f"\n{'=' * 70}\nRunning full experimental pipeline on {kg.name}\n{'=' * 70}")
    pipeline = HybridKGReasonerPipeline(kg=kg, encoder=encoder, cache_prefix=dataset_key)

    train_val = qa_data["train_val"]
    test_set = qa_data["test"]

    # Strict 3-way split to prevent data leakage between Reranker training & GA validation:
    # train_val -> reranker_train (60%) + ga_val (40%, unseen by reranker)
    pos_tv = [x for x in train_val if x["answerable"]]
    neg_tv = [x for x in train_val if not x["answerable"]]
    split_pos = max(1, int(len(pos_tv) * 0.62))
    split_neg = max(1, int(len(neg_tv) * 0.62))
    reranker_train = pos_tv[:split_pos] + neg_tv[:split_neg]
    ga_val_subset = pos_tv[split_pos:] + neg_tv[split_neg:]

    # 1. Train Contrastive Path Reranker ONLY on reranker_train
    print(
        f"[{kg.name}] Strict split: reranker_train={len(reranker_train)}, "
        f"ga_val={len(ga_val_subset)}, held_out_test={len(test_set)}"
    )
    train_samples, trap_samples = _extract_contrastive_training_samples(pipeline, reranker_train)
    print(
        f"[{kg.name}] Collected {len(train_samples)} contrastive groups + {len(trap_samples)} trap groups. "
        "Training compact InfoNCE reranker..."
    )
    reranker_hist = pipeline.reranker.fit(
        kg=kg,
        encoder=encoder,
        training_samples=train_samples,
        unanswerable_samples=trap_samples,
        entity_embs=pipeline.cal_entity_embs,
        relation_embs=pipeline.cal_relation_embs,
        epochs=35,
        lr=8e-3,
    )
    if reranker_hist:
        print(
            f"[{kg.name}] Contrastive reranker final epoch: loss={reranker_hist[-1]['loss']}, "
            f"pair_acc={reranker_hist[-1]['pair_acc']}"
        )

    # 2. Run Genetic Algorithm optimization on UNSEEN ga_val_subset (zero leakage!)
    print(f"[{kg.name}] Running Genetic Algorithm optimization ({ga_pop} pop x {ga_gens} gens) on unseen ga_val...")
    ga = GeneticHyperOptimizer(pop_size=ga_pop, generations=ga_gens, seed=42)
    ga_cfg = InferenceConfig(
        search_mode="hybrid",
        use_calibration=True,
        use_ga_params=True,
        use_contrastive_rag=True,
        use_hallucination_guard=True,
    )

    def ga_eval(params: SearchParams) -> dict[str, float]:
        return evaluate_dataset(pipeline, ga_val_subset, ga_cfg, params_override=params)

    best_params, ga_history = ga.optimize(ga_eval, seed_params=DEFAULT_PARAMS)
    pipeline.ga_params = best_params
    pipeline.ga_history = ga_history

    # Apply GA-tuned alpha_cal to calibrator
    pipeline.cal_entity_embs = pipeline.calibrator.recalibrate_with_alpha(kg, best_params.alpha_cal)
    pipeline.searcher_cal.update_embeddings(
        pipeline.cal_entity_embs, pipeline.cal_relation_embs, pipeline.triple_embs
    )
    pipeline.save_artifacts(ARTIFACT_DIR)
    print(f"[{kg.name}] GA Best Fitness: {ga_history[-1]['best_fitness']} | Params: {best_params.to_dict()}")

    # 3. Full Comparative & Ablation Study on HELD-OUT Test Set
    experiments: list[tuple[str, str, InferenceConfig]] = [
        (
            "bfs_baseline",
            "BFS (无启发基线)",
            InferenceConfig("bfs", False, False, False, False),
        ),
        (
            "dense_rag",
            "Dense-RAG (纯向量检索)",
            InferenceConfig("dense_rag", False, False, False, False),
        ),
        (
            "astar_only",
            "A* 语义启发式搜索",
            InferenceConfig("astar", False, False, False, False),
        ),
        (
            "mcts_only",
            "MCTS 蒙特卡洛树搜索",
            InferenceConfig("mcts", False, False, False, False),
        ),
        (
            "hybrid_base",
            "Hybrid (A*+MCTS)",
            InferenceConfig("hybrid", False, False, False, False),
        ),
        (
            "hybrid_calib",
            "Hybrid + 小样本特征校准",
            InferenceConfig("hybrid", True, False, False, False),
        ),
        (
            "hybrid_calib_con",
            "Hybrid + 校准 + 对比式RAG",
            InferenceConfig("hybrid", True, False, True, False),
        ),
        (
            "full_no_guard",
            "HybridKG (无幻觉门控消融)",
            InferenceConfig("hybrid", True, True, True, False),
        ),
        (
            "full_system",
            "HybridKG-Reasoner (完整框架)",
            InferenceConfig("hybrid", True, True, True, True),
        ),
    ]

    ablation_results: list[dict[str, Any]] = []
    for key, label, cfg in experiments:
        m = evaluate_dataset(pipeline, test_set, cfg)
        row = {"key": key, "label": label, **m}
        ablation_results.append(row)
        print(
            f"  [{key:18s}] Hits@1={m['hits1']:.3f} | Hits@3={m['hits3']:.3f} | "
            f"MRR={m['mrr']:.3f} | LT-H@1={m['long_tail_hits1']:.3f} | "
            f"HR={m['hallucination_rate']:.3f} | Safe-F1={m['safe_f1']:.3f} | "
            f"Lat={m['avg_latency_ms']:.1f}ms"
        )

    # 4. Abstention Threshold Sensitivity Sweep (for Hallucination-Accuracy Tradeoff Curve)
    threshold_sweep: list[dict[str, Any]] = []
    full_cfg = InferenceConfig("hybrid", True, True, True, True)
    for th in [0.25, 0.32, 0.38, 0.44, 0.50, 0.56, 0.62, 0.70]:
        p_copy = SearchParams(**best_params.__dict__)
        p_copy.theta_abstain = th
        m = evaluate_dataset(pipeline, test_set, full_cfg, params_override=p_copy)
        threshold_sweep.append(
            {
                "theta_abstain": th,
                "hits1": m["hits1"],
                "hallucination_rate": m["hallucination_rate"],
                "false_abstention_rate": m["false_abstention_rate"],
                "safe_f1": m["safe_f1"],
            }
        )

    calib_diag = pipeline.calibrator.get_diagnostics(kg, sample_limit=120)

    return {
        "dataset": kg.name,
        "dataset_key": dataset_key,
        "stats": qa_data["stats"],
        "reranker_history": reranker_hist,
        "ga_best_params": best_params.to_dict(),
        "ga_history": ga_history,
        "ablation_results": ablation_results,
        "threshold_sweep": threshold_sweep,
        "calibration_diagnostics": calib_diag,
    }


def generate_figures(all_results: dict[str, Any]) -> None:
    """Plot publication-quality 300-DPI figures directly from real experimental JSON."""
    _configure_matplotlib_fonts()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pub_fig_dir = ROOT / "frontend" / "public" / "figures"
    pub_fig_dir.mkdir(parents=True, exist_ok=True)

    zh_res = all_results["ai_scikg_zh"]
    en_res = all_results["webqsp_freebase"]

    def save_fig(fig: plt.Figure, filename: str) -> None:
        fig.savefig(FIG_DIR / filename, bbox_inches="tight")
        fig.savefig(pub_fig_dir / filename, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 1: Main Benchmark Comparison (Hits@1, MRR, Safe-F1 across datasets)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    short_names = [
        "BFS",
        "Dense-RAG",
        "A*",
        "MCTS",
        "Hybrid",
        "+Calib",
        "+ConRAG",
        "Full(w/o G)",
        "HybridKG",
    ]
    colors = ["#2563EB", "#10B981", "#F59E0B"]
    for ax, res, title in [
        (axes[0], zh_res, "(a) AI-SciKG-ZH (中文人工智能多跳基准)"),
        (axes[1], en_res, "(b) WebQSP-Freebase (公开多跳基准)"),
    ]:
        rows = res["ablation_results"]
        x = np.arange(len(rows))
        w = 0.26
        h1 = [r["hits1"] * 100 for r in rows]
        mrr = [r["mrr"] * 100 for r in rows]
        sf1 = [r["safe_f1"] * 100 for r in rows]
        ax.bar(x - w, h1, width=w, label="Hits@1 (%)", color=colors[0], alpha=0.92)
        ax.bar(x, mrr, width=w, label="MRR (%)", color=colors[1], alpha=0.92)
        ax.bar(x + w, sf1, width=w, label="Safe-F1 (%)", color=colors[2], alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel("得分 (%)", fontsize=10)
        ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.suptitle("不同检索推理方法与消融变体核心性能对比", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig1_main_comparison.png")

    # ------------------------------------------------------------------
    # Figure 2: Multi-Hop (1/2/3-hop) & Long-Tail Few-Shot Breakdown
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    selected_keys = ["bfs_baseline", "dense_rag", "astar_only", "hybrid_base", "hybrid_calib", "full_system"]
    key_labels = ["BFS", "Dense-RAG", "A*", "Hybrid", "Hybrid+Calib", "HybridKG(Full)"]
    palette = ["#94A3B8", "#64748B", "#3B82F6", "#8B5CF6", "#06B6D4", "#EF4444"]

    # Panel (a): AI-SciKG-ZH 1-hop / 2-hop / 3-hop
    zh_map = {r["key"]: r for r in zh_res["ablation_results"]}
    en_map = {r["key"]: r for r in en_res["ablation_results"]}
    hops_x = np.arange(3)
    w = 0.13
    for i, (k, lbl) in enumerate(zip(selected_keys, key_labels)):
        vals = [zh_map[k]["hop1_hits1"] * 100, zh_map[k]["hop2_hits1"] * 100, zh_map[k]["hop3_hits1"] * 100]
        axes[0].bar(hops_x + (i - 2.5) * w, vals, width=w, label=lbl, color=palette[i])
    axes[0].set_xticks(hops_x)
    axes[0].set_xticklabels(["1-Hop 单跳", "2-Hop 两跳", "3-Hop 三跳"], fontsize=9.5)
    axes[0].set_ylabel("Hits@1 (%)", fontsize=10)
    axes[0].set_ylim(0, 108)
    axes[0].set_title("(a) AI-SciKG-ZH 分跳数多跳推理准确率", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.8, ncol=2, loc="upper right")

    # Panel (b): Long-Tail Few-Shot Hits@1 across both datasets
    lt_x = np.arange(len(selected_keys))
    zh_lt = [zh_map[k]["long_tail_hits1"] * 100 for k in selected_keys]
    en_lt = [en_map[k]["long_tail_hits1"] * 100 for k in selected_keys]
    w2 = 0.34
    axes[1].bar(lt_x - w2 / 2, zh_lt, width=w2, label="AI-SciKG-ZH (长尾实体 degree<=3)", color="#2563EB")
    axes[1].bar(lt_x + w2 / 2, en_lt, width=w2, label="WebQSP-Freebase (长尾实体 degree<=3)", color="#10B981")
    axes[1].set_xticks(lt_x)
    axes[1].set_xticklabels(key_labels, rotation=22, ha="right", fontsize=8.8)
    axes[1].set_ylabel("Long-Tail Hits@1 (%)", fontsize=10)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("(b) 长尾小样本实体特征校准前后推理对比", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig2_multihop_longtail.png")

    # ------------------------------------------------------------------
    # Figure 3: GA Convergence & Contrastive Reranker Training Curve
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    gens = [g["generation"] for g in zh_res["ga_history"]]
    best_f = [g["best_fitness"] for g in zh_res["ga_history"]]
    mean_f = [g["mean_fitness"] for g in zh_res["ga_history"]]
    std_f = [g["std_fitness"] for g in zh_res["ga_history"]]
    axes[0].plot(gens, best_f, marker="o", linewidth=2.2, color="#2563EB", label="最优个体适应度 (Best)")
    axes[0].plot(gens, mean_f, marker="s", linewidth=1.8, linestyle="--", color="#10B981", label="种群平均适应度 (Mean)")
    axes[0].fill_between(
        gens,
        np.array(mean_f) - np.array(std_f),
        np.array(mean_f) + np.array(std_f),
        color="#10B981",
        alpha=0.16,
        label="种群标准差区间 (±1σ)",
    )
    axes[0].set_xlabel("进化代数 (Generation)", fontsize=10)
    axes[0].set_ylabel("多目标综合适应度 F(θ)", fontsize=10)
    axes[0].set_title("(a) 遗传算法多目标超参数收敛曲线 (AI-SciKG-ZH)", fontsize=10.5, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="lower right")

    # Panel (b): Contrastive Reranker InfoNCE Loss & Pair Accuracy
    rh = zh_res["reranker_history"]
    if rh:
        epochs = [r["epoch"] for r in rh]
        losses = [r["loss"] for r in rh]
        accs = [r["pair_acc"] * 100 for r in rh]
        ax_l = axes[1]
        ax_r = ax_l.twinx()
        l1 = ax_l.plot(epochs, losses, color="#EF4444", linewidth=2.1, label="InfoNCE+Margin 联合损失")
        l2 = ax_r.plot(epochs, accs, color="#2563EB", linewidth=2.1, linestyle="-.", label="正负路径判别准确率 (%)")
        ax_l.set_xlabel("训练轮次 (Epoch)", fontsize=10)
        ax_l.set_ylabel("对比损失值 (Loss)", color="#EF4444", fontsize=10)
        ax_r.set_ylabel("判别准确率 (%)", color="#2563EB", fontsize=10)
        ax_r.set_ylim(0, 108)
        ax_l.set_title("(b) 对比式检索重排器训练收敛过程", fontsize=10.5, fontweight="bold")
        ax_l.grid(True, linestyle="--", alpha=0.35)
        lines = l1 + l2
        ax_l.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "fig3_ga_contrastive_training.png")

    # ------------------------------------------------------------------
    # Figure 4: Few-Shot Feature Calibration PCA Space Before vs After
    # ------------------------------------------------------------------
    pts = zh_res["calibration_diagnostics"].get("points", [])
    if pts:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        lt = [p for p in pts if p["is_long_tail"]]
        hd = [p for p in pts if not p["is_long_tail"]]

        axes[0].scatter([p["raw_x"] for p in hd], [p["raw_y"] for p in hd], c="#2563EB", alpha=0.72, s=36, label="高频基类实体 (deg > 3)")
        axes[0].scatter([p["raw_x"] for p in lt], [p["raw_y"] for p in lt], c="#EF4444", marker="^", alpha=0.85, s=46, label="长尾小样本实体 (deg ≤ 3)")
        axes[0].set_title(
            f"(a) 校准前嵌入空间 PCA 投影 (平均余弦各向异性={zh_res['calibration_diagnostics']['raw_anisotropy']:.3f})",
            fontsize=10,
            fontweight="bold",
        )
        axes[0].grid(True, linestyle="--", alpha=0.3)
        axes[0].legend(fontsize=8.5)

        axes[1].scatter([p["cal_x"] for p in hd], [p["cal_y"] for p in hd], c="#2563EB", alpha=0.72, s=36, label="高频基类实体 (deg > 3)")
        axes[1].scatter([p["cal_x"] for p in lt], [p["cal_y"] for p in lt], c="#10B981", marker="^", alpha=0.85, s=46, label="校准后长尾实体 (deg ≤ 3)")
        axes[1].set_title(
            f"(b) 收缩原型校准后空间投影 (平均余弦各向异性={zh_res['calibration_diagnostics']['calibrated_anisotropy']:.3f})",
            fontsize=10,
            fontweight="bold",
        )
        axes[1].grid(True, linestyle="--", alpha=0.3)
        axes[1].legend(fontsize=8.5)
        fig.suptitle("小样本特征分布校准前后实体嵌入空间几何结构对比", fontsize=12.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        save_fig(fig, "fig4_calibration_pca.png")

    # ------------------------------------------------------------------
    # Figure 5: Hallucination Suppression & Threshold Sensitivity Analysis
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))
    # Panel (a): Hallucination Rate across key methods
    comp_keys = ["dense_rag", "astar_only", "hybrid_base", "full_no_guard", "full_system"]
    comp_lbls = ["Dense-RAG", "A* Only", "Hybrid(A*+MCTS)", "Full(w/o Guard)", "HybridKG(Full)"]
    x = np.arange(len(comp_keys))
    w = 0.34
    zh_hr = [zh_map[k]["hallucination_rate"] * 100 for k in comp_keys]
    en_hr = [en_map[k]["hallucination_rate"] * 100 for k in comp_keys]
    axes[0].bar(x - w / 2, zh_hr, width=w, label="AI-SciKG-ZH 幻觉率 (%)", color="#EF4444", alpha=0.88)
    axes[0].bar(x + w / 2, en_hr, width=w, label="WebQSP-Freebase 幻觉率 (%)", color="#F97316", alpha=0.88)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_lbls, rotation=18, ha="right", fontsize=8.8)
    axes[0].set_ylabel("不可回答查询幻觉率 HR (%) ↓", fontsize=10)
    axes[0].set_ylim(0, 112)
    axes[0].set_title("(a) 幻觉抑制门控对不可回答陷阱查询的拦截效果", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    # Panel (b): Abstention threshold sensitivity curve on AI-SciKG-ZH
    sw = zh_res["threshold_sweep"]
    ths = [s["theta_abstain"] for s in sw]
    axes[1].plot(ths, [s["hits1"] * 100 for s in sw], marker="o", linewidth=2.0, color="#2563EB", label="可回答查询 Hits@1 (%) ↑")
    axes[1].plot(ths, [s["hallucination_rate"] * 100 for s in sw], marker="s", linewidth=2.0, color="#EF4444", label="不可回答查询幻觉率 HR (%) ↓")
    axes[1].plot(ths, [s["safe_f1"] * 100 for s in sw], marker="^", linewidth=2.3, color="#10B981", label="安全忠实度 Safe-F1 (%) ↑")
    opt_th = zh_res["ga_best_params"]["theta_abstain"]
    axes[1].axvline(opt_th, color="#6366F1", linestyle=":", linewidth=1.8, label=f"GA 最优阈值 θ={opt_th:.2f}")
    axes[1].set_xlabel("证据置信度拒答阈值 θ_abstain", fontsize=10)
    axes[1].set_ylabel("指标百分比 (%)", fontsize=10)
    axes[1].set_ylim(-2, 108)
    axes[1].set_title("(b) 拒答阈值灵敏度分析与准确率-幻觉权衡曲线", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.2, loc="best")

    fig.tight_layout()
    save_fig(fig, "fig5_hallucination_tradeoff.png")
    print(f"Saved 5 publication-ready figures to {FIG_DIR} and {pub_fig_dir}")


def main() -> None:
    t0 = time.perf_counter()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Ensure both datasets exist
    zh_kg_path = DATA_DIR / "ai_scikg_zh" / "kg.json"
    zh_qa_path = DATA_DIR / "ai_scikg_zh" / "qa_benchmark.json"
    if zh_kg_path.exists() and zh_qa_path.exists():
        kg_zh = KnowledgeGraph.load_json(zh_kg_path)
        qa_zh = json.loads(zh_qa_path.read_text(encoding="utf-8"))
    else:
        kg_zh, qa_zh = build_ai_scikg_zh()

    en_kg_path = DATA_DIR / "webqsp_freebase" / "kg.json"
    en_qa_path = DATA_DIR / "webqsp_freebase" / "qa_benchmark.json"
    if en_kg_path.exists() and en_qa_path.exists():
        kg_en = KnowledgeGraph.load_json(en_kg_path)
        qa_en = json.loads(en_qa_path.read_text(encoding="utf-8"))
    else:
        kg_en, qa_en = build_webqsp_benchmark()

    # Step 2: Shared multilingual GPU semantic encoder
    encoder = SemanticEncoder(cache_dir=DATA_DIR / "cache")

    # Step 3: Run full experiments on both datasets
    res_zh = run_benchmark_suite("ai_scikg_zh", kg_zh, qa_zh, encoder, ga_pop=12, ga_gens=8)
    res_en = run_benchmark_suite("webqsp_freebase", kg_en, qa_en, encoder, ga_pop=10, ga_gens=6)

    all_results = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": encoder.device,
        "embedding_model": encoder.model_name,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "ai_scikg_zh": res_zh,
        "webqsp_freebase": res_en,
    }
    out_json = EXP_DIR / "results.json"
    out_json.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full experimental results to {out_json} (elapsed {all_results['total_runtime_sec']}s)")

    # Step 4: Generate publication figures
    generate_figures(all_results)


if __name__ == "__main__":
    main()
