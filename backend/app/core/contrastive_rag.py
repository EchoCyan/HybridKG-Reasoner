"""Contrastive Retrieval-Augmented Path Reranker (Zero-Overfit Metric Contrastive Scorer).

Uses pretrained full-path & relation-chain semantic alignment, query-to-path concept
grounding overlap, and structural consistency features inside a compact regularized
PyTorch contrastive reranker trained with:
  1. InfoNCE listwise contrastive loss over (positive, hard-negative) path groups;
  2. Pairwise hard-negative ranking margin loss;
  3. Unanswerable hallucination-trap calibration BCE loss.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import SemanticEncoder
from .graph import KnowledgeGraph
from .search import ReasoningPath


_EN_STOP = {
    "what", "who", "where", "when", "which", "how", "is", "are", "was", "were",
    "did", "do", "does", "the", "a", "an", "in", "of", "to", "for", "on", "at",
    "by", "with", "from", "that", "this", "it", "be", "been", "has", "have",
    "had", "and", "or", "as", "into", "about", "there", "their", "his", "her",
}


class _CompactContrastiveNet(nn.Module):
    """Low-variance contrastive path reranker (~500 params) preventing few-shot memorization."""

    def __init__(self, feat_dim: int = 14) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 24),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(24, 1),
        )
        self.linear_skip = nn.Linear(feat_dim, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = self.norm(feats)
        return (self.mlp(x) + self.linear_skip(x)).squeeze(-1)


class ContrastivePathReranker:
    """Trains and runs contrastive path reranking & hallucination risk calibration."""

    def __init__(
        self,
        emb_dim: int = 384,
        temperature: float = 0.25,
        margin: float = 0.50,
        device: str | None = None,
    ) -> None:
        self.emb_dim = emb_dim
        self.temperature = temperature
        self.margin = margin
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _CompactContrastiveNet(feat_dim=14).to(self.device)
        self.is_trained = False
        self.train_history: list[dict[str, float]] = []

    @staticmethod
    def _path_verbalization(path: ReasoningPath) -> tuple[str, str]:
        rel_phrases = [SemanticEncoder.relation_to_phrase(e.relation) for e in path.edges]
        rel_chain = " -> ".join(rel_phrases)
        parts = [path.start_entity]
        for e, rp in zip(path.edges, rel_phrases):
            parts.append(f"{rp} {e.tail}")
        full_text = " , ".join(parts)
        return full_text, rel_chain

    @staticmethod
    def _concept_coverage(question: str, path_text: str) -> tuple[float, float]:
        """Compute (token_overlap_ratio, out_of_path_novelty) for hallucination detection."""
        q_low = question.lower()
        p_low = path_text.lower()
        # Extract meaningful English words & Chinese bigrams
        en_tokens = [
            w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", q_low) if w not in _EN_STOP
        ]
        zh_chars = re.findall(r"[\u4e00-\u9fff]+", q_low)
        zh_bigrams: list[str] = []
        for seg in zh_chars:
            # Strip common question helper phrases
            for stop in ("是什么", "哪位学者", "哪个", "哪家", "哪所", "哪些", "有多少", "多少", "什么", "叫什么", "是由", "属于", "所属", "提出", "基于", "发表于", "评测于", "应用于", "核心机制"):
                seg = seg.replace(stop, " ")
            for part in seg.split():
                if len(part) >= 2:
                    for i in range(len(part) - 1):
                        zh_bigrams.append(part[i : i + 2])

        tokens = en_tokens + zh_bigrams
        if not tokens:
            return 0.5, 0.0
        matched = sum(1 for tok in tokens if tok in p_low)
        overlap = matched / len(tokens)
        # Detect specific numeric/year/code tokens (e.g. "2099", "QG-9000", "FoldX-99") absent in path
        code_tokens = re.findall(r"(?:[a-z]+-\d+|\b20[2-9]\d\b|\b19\d\d\b|#\d+)", q_low)
        unmatched_codes = sum(1 for c in code_tokens if c not in p_low)
        code_mismatch = min(1.0, unmatched_codes / max(1, len(code_tokens))) if code_tokens else 0.0
        return float(overlap), float(code_mismatch)

    def extract_batch_features(
        self,
        kg: KnowledgeGraph,
        encoder: SemanticEncoder,
        question: str,
        paths: list[ReasoningPath],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        entity_embs: np.ndarray,
        relation_embs: np.ndarray,
    ) -> np.ndarray:
        """Extract 14 domain-general semantic, structural & grounding features [N, 14]."""
        full_texts: list[str] = []
        rel_chains: list[str] = []
        for p in paths:
            ft, rc = self._path_verbalization(p)
            full_texts.append(ft)
            rel_chains.append(rc)

        combined = encoder.encode(full_texts + rel_chains, batch_size=128)
        n = len(paths)
        path_text_embs = combined[:n]
        rel_chain_embs = combined[n:]

        path_text_sims = path_text_embs @ q_vec
        rel_chain_sims = rel_chain_embs @ q_vec

        feats = np.zeros((n, 14), dtype=np.float32)
        for i, p in enumerate(paths):
            rel_sims = []
            for e in p.edges:
                rid = kg.relation_to_id.get(e.relation)
                if rid is not None:
                    rel_sims.append(float(np.dot(q_vec, relation_embs[rid])))
            mean_rel = float(np.mean(rel_sims)) if rel_sims else 0.0
            min_rel = float(min(rel_sims)) if rel_sims else 0.0
            max_rel = float(max(rel_sims)) if rel_sims else 0.0
            last_rel = float(rel_sims[-1]) if rel_sims else 0.0

            eid = kg.entity_to_id.get(p.end_entity)
            end_sim = float(np.dot(q_ent_vec, entity_embs[eid])) if eid is not None else 0.0
            deg = kg.entity_degree.get(p.end_entity, 1)
            log_deg = float(np.log1p(deg) / 5.0)
            hop_norm = float(p.hop_count) / 3.0
            inv_ratio = sum(1 for e in p.edges if e.is_inverse) / max(p.hop_count, 1)
            unique_ents = len({p.start_entity} | {e.tail for e in p.edges})
            no_cycle = 1.0 if unique_ents == p.hop_count + 1 else 0.0
            overlap, code_mismatch = self._concept_coverage(question, full_texts[i])

            feats[i] = [
                float(path_text_sims[i]),
                float(rel_chain_sims[i]),
                mean_rel,
                min_rel,
                max_rel,
                last_rel,
                end_sim,
                float(p.search_score),
                hop_norm,
                inv_ratio,
                log_deg,
                no_cycle,
                overlap,
                code_mismatch,
            ]
        return feats

    def fit(
        self,
        kg: KnowledgeGraph,
        encoder: SemanticEncoder,
        training_samples: list[dict[str, Any]],
        unanswerable_samples: list[dict[str, Any]],
        entity_embs: np.ndarray,
        relation_embs: np.ndarray,
        epochs: int = 35,
        lr: float = 8e-3,
    ) -> list[dict[str, float]]:
        """Train compact metric contrastive reranker with InfoNCE + Margin + Trap Calibration."""
        pos_groups: list[np.ndarray] = []
        for s in training_samples:
            all_paths = [s["pos_path"]] + s["neg_paths"]
            if len(all_paths) < 2:
                continue
            feats = self.extract_batch_features(
                kg,
                encoder,
                s["question"],
                all_paths,
                s["q_vec"],
                s["q_ent_vec"],
                entity_embs,
                relation_embs,
            )
            pos_groups.append(feats)

        trap_groups: list[np.ndarray] = []
        for u in unanswerable_samples:
            if not u["paths"]:
                continue
            feats = self.extract_batch_features(
                kg,
                encoder,
                u["question"],
                u["paths"],
                u["q_vec"],
                u["q_ent_vec"],
                entity_embs,
                relation_embs,
            )
            trap_groups.append(feats)

        if not pos_groups:
            return []

        torch.manual_seed(42)
        self.model = _CompactContrastiveNet(feat_dim=14).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=3e-2)
        self.train_history = []
        rng = np.random.default_rng(42)

        for epoch in range(1, epochs + 1):
            self.model.train()
            order = rng.permutation(len(pos_groups))
            total_loss = 0.0
            correct = 0

            for gi in order:
                ft_t = torch.from_numpy(pos_groups[int(gi)]).to(self.device)
                logits = self.model(ft_t)

                # 1. InfoNCE listwise contrastive loss (index 0 is positive)
                loss_infonce = F.cross_entropy(
                    (logits / self.temperature).unsqueeze(0),
                    torch.tensor([0], device=self.device),
                )
                # 2. Hard-negative ranking margin loss
                pos_logit = logits[0]
                neg_logits = logits[1:]
                loss_margin = F.relu(self.margin - (pos_logit - neg_logits)).mean()
                # 3. Calibrated probability BCE
                targets = torch.cat(
                    [
                        torch.ones(1, device=self.device),
                        torch.zeros(len(neg_logits), device=self.device),
                    ]
                )
                loss_bce = F.binary_cross_entropy_with_logits(logits, targets)
                loss = 0.40 * loss_infonce + 0.35 * loss_margin + 0.25 * loss_bce

                # 4. Unanswerable hallucination trap suppression loss
                if trap_groups:
                    ti = int(rng.integers(0, len(trap_groups)))
                    uft_t = torch.from_numpy(trap_groups[ti]).to(self.device)
                    u_logits = self.model(uft_t)
                    loss_trap = F.binary_cross_entropy_with_logits(
                        u_logits, torch.zeros_like(u_logits)
                    )
                    loss = loss + 0.45 * loss_trap

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()

                total_loss += float(loss.item())
                if int(torch.argmax(logits).item()) == 0:
                    correct += 1

            self.train_history.append(
                {
                    "epoch": epoch,
                    "loss": round(total_loss / len(pos_groups), 4),
                    "pair_acc": round(correct / len(pos_groups), 4),
                }
            )

        self.is_trained = True
        self.model.eval()
        return self.train_history

    @torch.no_grad()
    def rerank(
        self,
        kg: KnowledgeGraph,
        encoder: SemanticEncoder,
        question: str,
        paths: list[ReasoningPath],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        entity_embs: np.ndarray,
        relation_embs: np.ndarray,
        gamma_contrast: float = 0.55,
    ) -> tuple[list[ReasoningPath], float, float]:
        """Rerank paths and return (reranked_paths, contrastive_margin, top_concept_score)."""
        if not paths:
            return [], 0.0, 0.0

        feats = self.extract_batch_features(
            kg, encoder, question, paths, q_vec, q_ent_vec, entity_embs, relation_embs
        )
        path_text_sims = feats[:, 0]
        overlaps = feats[:, 12]
        code_mismatches = feats[:, 13]

        if not self.is_trained:
            probs = 1.0 / (1.0 + np.exp(-5.0 * (path_text_sims - 0.45)))
        else:
            self.model.eval()
            ft_t = torch.from_numpy(feats).to(self.device)
            logits = self.model(ft_t)
            probs = torch.sigmoid(logits).detach().cpu().numpy()

        reranked: list[ReasoningPath] = []
        for i, (p, prob) in enumerate(zip(paths, probs)):
            norm_search = float(1.0 / (1.0 + math.exp(-3.5 * (p.search_score - 0.30))))
            text_align = max(0.0, min(1.0, float(path_text_sims[i])))
            # Penalize paths when question contains explicit mismatched codes/years/out-of-domain cues
            penalty = 0.25 * float(code_mismatches[i])
            calibrated_prob = max(0.0, float(prob) - penalty)
            fused = (
                (1.0 - gamma_contrast) * (0.55 * norm_search + 0.45 * text_align)
                + gamma_contrast * calibrated_prob
            )
            reranked.append(
                ReasoningPath(
                    start_entity=p.start_entity,
                    end_entity=p.end_entity,
                    edges=p.edges,
                    search_score=p.search_score,
                    semantic_score=float(
                        max(0.0, 0.55 * text_align + 0.30 * p.semantic_score + 0.15 * float(overlaps[i]) - penalty)
                    ),
                    contrastive_score=calibrated_prob,
                    final_score=float(max(0.0, fused)),
                    source_method=p.source_method,
                )
            )

        reranked.sort(key=lambda p: -p.final_score)
        top_ans = reranked[0].end_entity
        second_score = 0.0
        for p in reranked[1:]:
            if p.end_entity != top_ans:
                second_score = p.contrastive_score
                break
        margin = max(0.0, float(reranked[0].contrastive_score - second_score))
        top_ground = max(0.0, min(1.0, float(reranked[0].semantic_score)))
        return reranked, margin, top_ground

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "emb_dim": self.emb_dim,
                "train_history": self.train_history,
            },
            path,
        )

    def load(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.emb_dim = ckpt["emb_dim"]
        self.model = _CompactContrastiveNet(feat_dim=14).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.train_history = ckpt.get("train_history", [])
        self.is_trained = True
        return True
