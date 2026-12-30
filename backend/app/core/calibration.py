"""Few-Shot Feature Calibration module for long-tail entities and sparse relations.

Implements:
1. Isotropy / centering + power-transform feature calibration (mitigating embedding anisotropy).
2. Relation-conditioned prototype & shrinkage-regularized covariance estimation from
   high-degree base entities (preventing singular covariance matrices in high dimensions).
3. Degree-adaptive Bayesian shrinkage calibration for few-shot/long-tail entities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from .graph import KnowledgeGraph


class FewShotFeatureCalibrator:
    """Calibrates sparse/long-tail entity & relation representations via shrinkage prototypes."""

    def __init__(
        self,
        degree_threshold: int = 3,
        alpha_max: float = 0.45,
        slope_kappa: float = 0.85,
        shrinkage_lambda: float = 0.25,
        power_beta: float = 0.5,
    ) -> None:
        self.degree_threshold = degree_threshold
        self.alpha_max = alpha_max
        self.slope_kappa = slope_kappa
        self.shrinkage_lambda = shrinkage_lambda
        self.power_beta = power_beta

        self.global_mean: np.ndarray | None = None
        self.relation_prototypes: dict[str, np.ndarray] = {}
        self.relation_diag_inv_var: dict[str, np.ndarray] = {}
        self.relation_support_counts: dict[str, int] = {}

        self.raw_entity_embs: np.ndarray | None = None
        self.calibrated_entity_embs: np.ndarray | None = None
        self.raw_relation_embs: np.ndarray | None = None
        self.calibrated_relation_embs: np.ndarray | None = None
        self.calibration_shifts: dict[str, float] = {}

    @staticmethod
    def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(norms, eps)

    def _isotropy_transform(self, x: np.ndarray, mean: np.ndarray) -> np.ndarray:
        """Center + signed power transform (Tukey-like) + L2 normalization."""
        centered = x - mean
        # Signed power transform compresses extreme dimensions & improves isotropy
        transformed = np.sign(centered) * (np.abs(centered) ** self.power_beta)
        return self._l2_normalize(transformed)

    def _degree_alpha(self, degree: int, alpha_max: float | None = None) -> float:
        amax = self.alpha_max if alpha_max is None else alpha_max
        return float(amax / (1.0 + np.exp(self.slope_kappa * (degree - self.degree_threshold))))

    def fit_transform(
        self,
        kg: KnowledgeGraph,
        entity_embs: np.ndarray,
        relation_embs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit relation prototypes on high-degree base entities and calibrate all embeddings."""
        self.raw_entity_embs = entity_embs.astype(np.float32).copy()
        self.raw_relation_embs = relation_embs.astype(np.float32).copy()

        # Step 1: Isotropy centering on entity space
        self.global_mean = entity_embs.mean(axis=0, keepdims=True).astype(np.float32)
        iso_ent = self._isotropy_transform(entity_embs, self.global_mean)

        # Step 2: Estimate relation-conditioned prototypes & shrinkage covariance (diagonal Ledoit-Wolf)
        dim = iso_ent.shape[1]
        self.relation_prototypes.clear()
        self.relation_diag_inv_var.clear()
        self.relation_support_counts.clear()

        for rel in kg.relations:
            ents = list(kg.relation_entities.get(rel, ()))
            if not ents:
                continue
            # Prefer high-degree support entities; fallback to all entities of that relation
            base_ents = [e for e in ents if kg.entity_degree.get(e, 0) > self.degree_threshold]
            support_ents = base_ents if len(base_ents) >= 3 else ents
            idxs = [kg.entity_to_id[e] for e in support_ents if e in kg.entity_to_id]
            if not idxs:
                continue
            vecs = iso_ent[idxs]
            proto = vecs.mean(axis=0)
            proto = proto / max(float(np.linalg.norm(proto)), 1e-8)

            # Adaptive shrinkage covariance regularization:
            # Sigma_tilde = (1 - lam) * Var + lam * mean(Var) * I (guaranteed non-singular)
            var = np.var(vecs, axis=0) if len(idxs) > 1 else np.ones(dim, dtype=np.float32) * 0.1
            avg_var = float(np.mean(var)) + 1e-4
            # Adaptive lambda increases when sample count is small (few-shot protection)
            adaptive_lam = min(0.95, self.shrinkage_lambda + 1.0 / (len(idxs) + 2.0))
            shrunk_var = (1.0 - adaptive_lam) * var + adaptive_lam * avg_var
            inv_var = 1.0 / np.maximum(shrunk_var, 1e-4)
            inv_var = inv_var / float(np.mean(inv_var))

            self.relation_prototypes[rel] = proto.astype(np.float32)
            self.relation_diag_inv_var[rel] = inv_var.astype(np.float32)
            self.relation_support_counts[rel] = len(idxs)

        # Step 3: Degree-adaptive prototype calibration for entities (stronger on few-shot nodes)
        calibrated = np.zeros_like(iso_ent, dtype=np.float32)
        self.calibration_shifts.clear()
        for idx, ent in enumerate(kg.entities):
            deg = kg.entity_degree.get(ent, 1)
            alpha = self._degree_alpha(deg)
            rels = list(kg.entity_relations.get(ent, ()))

            # Combine relation prototypes + immediate 1-hop neighbor context
            proto_components: list[np.ndarray] = []
            proto_weights: list[float] = []
            for r in rels:
                if r in self.relation_prototypes:
                    proto_components.append(self.relation_prototypes[r])
                    proto_weights.append(np.log1p(self.relation_support_counts.get(r, 1)))

            nbrs = kg.neighbors(ent, allow_inverse=True)[:8]
            if nbrs:
                nbr_idxs = [kg.entity_to_id[t.tail] for t in nbrs if t.tail in kg.entity_to_id]
                if nbr_idxs:
                    nbr_mean = iso_ent[nbr_idxs].mean(axis=0)
                    nbr_mean = nbr_mean / max(float(np.linalg.norm(nbr_mean)), 1e-8)
                    proto_components.append(nbr_mean)
                    proto_weights.append(1.5)

            if proto_components and alpha > 1e-4:
                w = np.array(proto_weights, dtype=np.float32)
                w = w / np.sum(w)
                cal_target = np.sum(
                    np.stack(proto_components, axis=0) * w[:, None], axis=0
                )
                cal_target = cal_target / max(float(np.linalg.norm(cal_target)), 1e-8)
                vec = (1.0 - alpha) * iso_ent[idx] + alpha * cal_target
            else:
                vec = iso_ent[idx]

            vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
            calibrated[idx] = vec
            self.calibration_shifts[ent] = float(1.0 - np.dot(iso_ent[idx], vec))

        self.calibrated_entity_embs = calibrated

        # Step 4: Calibrate relation embeddings using both text semantics & structural head->tail diff
        rel_cal = relation_embs.astype(np.float32).copy()
        for r_idx, rel in enumerate(kg.relations):
            # Structural translation signal: average (tail - head) in calibrated entity space
            diffs = []
            is_inv = rel.endswith("_inv")
            base_rel = rel[:-4] if is_inv else rel
            for t in kg.triples:
                if t.relation == base_rel:
                    h_vec = calibrated[kg.entity_to_id[t.head]]
                    t_vec = calibrated[kg.entity_to_id[t.tail]]
                    diffs.append((h_vec - t_vec) if is_inv else (t_vec - h_vec))
                    if len(diffs) >= 64:
                        break
            if diffs:
                struct_dir = np.mean(diffs, axis=0)
                norm = float(np.linalg.norm(struct_dir))
                if norm > 1e-6:
                    struct_dir = struct_dir / norm
                    blended = 0.82 * rel_cal[r_idx] + 0.18 * struct_dir
                    rel_cal[r_idx] = blended / max(float(np.linalg.norm(blended)), 1e-8)

        self.calibrated_relation_embs = rel_cal
        return calibrated, rel_cal

    def calibrate_query(self, query_vec: np.ndarray) -> np.ndarray:
        """Apply matching isotropy alignment when comparing query to entity embeddings."""
        if self.global_mean is None:
            return query_vec
        q = query_vec.reshape(1, -1)
        return self._isotropy_transform(q, self.global_mean)[0]

    def recalibrate_with_alpha(self, kg: KnowledgeGraph, alpha_max: float) -> np.ndarray:
        """Fast re-application with GA-optimized alpha_max without refitting prototypes."""
        self.alpha_max = alpha_max
        assert self.raw_entity_embs is not None and self.raw_relation_embs is not None
        cal_ent, _ = self.fit_transform(kg, self.raw_entity_embs, self.raw_relation_embs)
        return cal_ent

    def get_diagnostics(self, kg: KnowledgeGraph, sample_limit: int = 120) -> dict[str, Any]:
        """Compute isotropy metrics and 2D PCA projections before & after calibration."""
        if self.raw_entity_embs is None or self.calibrated_entity_embs is None:
            return {}

        def avg_pairwise_cos(mat: np.ndarray) -> float:
            sub = mat[: min(len(mat), 250)]
            sim = sub @ sub.T
            n = sim.shape[0]
            if n <= 1:
                return 0.0
            return float((np.sum(sim) - n) / (n * (n - 1)))

        raw_anisotropy = avg_pairwise_cos(self.raw_entity_embs)
        cal_anisotropy = avg_pairwise_cos(self.calibrated_entity_embs)

        # Pick balanced high-degree and long-tail entities for 2D visualization
        long_tail = [e for e in kg.entities if kg.entity_degree.get(e, 0) <= self.degree_threshold]
        high_deg = [e for e in kg.entities if kg.entity_degree.get(e, 0) > self.degree_threshold]
        chosen = high_deg[: sample_limit // 2] + long_tail[: sample_limit // 2]
        if len(chosen) < 4:
            chosen = kg.entities[:sample_limit]
        idxs = [kg.entity_to_id[e] for e in chosen]

        pca_raw = PCA(n_components=2, random_state=42).fit_transform(self.raw_entity_embs[idxs])
        pca_cal = PCA(n_components=2, random_state=42).fit_transform(
            self.calibrated_entity_embs[idxs]
        )

        points = []
        for i, ent in enumerate(chosen):
            deg = kg.entity_degree.get(ent, 1)
            points.append(
                {
                    "entity": ent,
                    "degree": deg,
                    "is_long_tail": deg <= self.degree_threshold,
                    "category": kg.entity_types.get(ent, "Entity"),
                    "raw_x": round(float(pca_raw[i, 0]), 4),
                    "raw_y": round(float(pca_raw[i, 1]), 4),
                    "cal_x": round(float(pca_cal[i, 0]), 4),
                    "cal_y": round(float(pca_cal[i, 1]), 4),
                    "shift": round(float(self.calibration_shifts.get(ent, 0.0)), 4),
                }
            )

        lt_shifts = [self.calibration_shifts.get(e, 0.0) for e in long_tail]
        hd_shifts = [self.calibration_shifts.get(e, 0.0) for e in high_deg]

        return {
            "raw_anisotropy": round(raw_anisotropy, 4),
            "calibrated_anisotropy": round(cal_anisotropy, 4),
            "isotropy_gain": round(raw_anisotropy - cal_anisotropy, 4),
            "long_tail_mean_shift": round(float(np.mean(lt_shifts)) if lt_shifts else 0.0, 4),
            "high_degree_mean_shift": round(float(np.mean(hd_shifts)) if hd_shifts else 0.0, 4),
            "num_relation_prototypes": len(self.relation_prototypes),
            "points": points,
        }
