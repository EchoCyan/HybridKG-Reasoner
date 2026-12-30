"""Semantic dense encoder with GPU acceleration, caching, and lexical entity linking."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


class SemanticEncoder:
    """Multilingual sentence embedding encoder with persistent numpy cache."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_dir: str | Path = "data/cache",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._mem_cache: dict[str, np.ndarray] = {}

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        missing: list[str] = []
        missing_set: set[str] = set()
        for t in texts:
            if t not in self._mem_cache and t not in missing_set:
                missing.append(t)
                missing_set.add(t)

        if missing:
            model = self._load_model()
            vecs = model.encode(
                missing,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            for t, v in zip(missing, vecs):
                self._mem_cache[t] = v

        return np.vstack([self._mem_cache[t] for t in texts]).astype(np.float32)

    def encode_cached_corpus(
        self, cache_key: str, texts: Sequence[str], batch_size: int = 128
    ) -> np.ndarray:
        """Encode a fixed corpus (entities or relations) with disk caching."""
        sig = hashlib.sha256(
            (self.model_name + "|" + str(len(texts)) + "|" + "|".join(texts[:20])).encode("utf-8")
        ).hexdigest()[:12]
        cache_path = self.cache_dir / f"{cache_key}_{sig}.npy"
        if cache_path.exists():
            arr = np.load(cache_path).astype(np.float32)
            if arr.shape[0] == len(texts):
                for t, v in zip(texts, arr):
                    self._mem_cache[t] = v
                return arr

        arr = self.encode(texts, batch_size=batch_size)
        np.save(cache_path, arr)
        return arr

    @staticmethod
    def relation_to_phrase(relation: str) -> str:
        """Convert symbolic relation names into natural semantic phrases."""
        is_inv = relation.endswith("_inv")
        base = relation[:-4] if is_inv else relation
        zh_map = {
            "提出": ("提出/发明", "由谁提出/发明"),
            "作者": ("作者/创建者", "创作/开发了"),
            "所属机构": ("所属机构/工作单位", "旗下学者/成员"),
            "基于": ("基于/继承自", "演化/衍生出"),
            "应用于": ("应用于/用于任务", "常用方法/模型"),
            "发表于": ("发表于会议/期刊", "收录论文/方法"),
            "评测于": ("评测于数据集", "评测了模型"),
            "提出于": ("提出年份", "当年提出"),
            "核心机制": ("核心技术/机制", "应用该机制的模型"),
            "前驱技术": ("前驱/基础技术", "后续改进技术"),
            "竞争模型": ("同类/对比模型", "同类/对比模型"),
            "开源方": ("开源组织/公司", "开源了模型"),
            "directed_by": ("directed by", "directed movie"),
            "starred_actors": ("starred actor", "acted in movie"),
            "written_by": ("written by", "wrote movie"),
            "has_genre": ("has genre", "movies in genre"),
            "release_year": ("released in year", "movies released in"),
            "in_language": ("in language", "movies in language"),
            "has_tags": ("has tag", "movies tagged with"),
            "has_imdb_votes": ("imdb votes", "movies with votes"),
            "has_imdb_rating": ("imdb rating", "movies with rating"),
        }
        if base in zh_map:
            return zh_map[base][1] if is_inv else zh_map[base][0]
        readable = base.replace(".", " ").replace("_", " ")
        return f"inverse of {readable}" if is_inv else readable


class EntityLinker:
    """Hybrid lexical + dense semantic entity linker for natural language questions."""

    def __init__(
        self,
        entities: list[str],
        entity_embeddings: np.ndarray,
        encoder: SemanticEncoder,
    ) -> None:
        self.entities = entities
        self.entity_embeddings = entity_embeddings
        self.encoder = encoder
        # Sort longest first for greedy exact substring matching
        self._sorted_entities = sorted(entities, key=len, reverse=True)
        self._lower_map = {e.lower(): e for e in entities}

    def link(self, question: str, top_k: int = 3) -> list[tuple[str, float]]:
        # 1. Explicit bracketed entities e.g. MetaQA "[The Matrix]"
        bracketed = re.findall(r"\[([^\]]+)\]", question)
        found: list[tuple[str, float]] = []
        seen: set[str] = set()

        for cand in bracketed:
            if cand in self._lower_map.values():
                if cand not in seen:
                    found.append((cand, 1.0))
                    seen.add(cand)
            elif cand.lower() in self._lower_map:
                ent = self._lower_map[cand.lower()]
                if ent not in seen:
                    found.append((ent, 1.0))
                    seen.add(ent)

        # 2. Exact case-insensitive substring matching (longest entities prioritized)
        q_lower = question.lower()
        for ent in self._sorted_entities:
            if len(ent) < 2:
                continue
            ent_lower = ent.lower()
            # Avoid partial word hits inside English words
            if ent_lower.isascii() and len(ent_lower) <= 5:
                pattern = rf"(?<![a-z0-9]){re.escape(ent_lower)}(?![a-z0-9])"
                matched = re.search(pattern, q_lower) is not None
            else:
                matched = ent_lower in q_lower
            if matched and ent not in seen:
                # Prefer longer exact matches
                score = min(0.99, 0.85 + 0.015 * min(len(ent), 9))
                found.append((ent, score))
                seen.add(ent)
            if len(found) >= top_k:
                break

        # 3. Semantic fallback if lexical matching found fewer than top_k
        if len(found) < top_k and len(self.entities) > 0:
            q_vec = self.encoder.encode([question])[0]
            sims = self.entity_embeddings @ q_vec
            top_idx = np.argsort(-sims)[: top_k * 2]
            for idx in top_idx:
                ent = self.entities[int(idx)]
                sim = float(sims[int(idx)])
                if ent not in seen and sim > 0.35:
                    found.append((ent, round(sim * 0.8, 4)))
                    seen.add(ent)
                if len(found) >= top_k:
                    break

        found.sort(key=lambda x: -x[1])
        return found[:top_k]
