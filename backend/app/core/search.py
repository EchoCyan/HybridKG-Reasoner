"""Hybrid Heuristic Path Search Engine: BFS, Dense-RAG, A*, MCTS, and Hybrid A*+MCTS."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .graph import KnowledgeGraph, Triple


@dataclass
class SearchParams:
    """Hyperparameters tuned by Genetic Algorithm (8-gene chromosome)."""

    w_hop: float = 0.22
    w_rel: float = 0.78
    w_heur: float = 0.65
    c_puct: float = 1.35
    alpha_cal: float = 0.42
    gamma_contrast: float = 0.55
    beta_path: float = 0.68
    theta_abstain: float = 0.42

    def to_dict(self) -> dict[str, float]:
        return {
            "w_hop": round(self.w_hop, 4),
            "w_rel": round(self.w_rel, 4),
            "w_heur": round(self.w_heur, 4),
            "c_puct": round(self.c_puct, 4),
            "alpha_cal": round(self.alpha_cal, 4),
            "gamma_contrast": round(self.gamma_contrast, 4),
            "beta_path": round(self.beta_path, 4),
            "theta_abstain": round(self.theta_abstain, 4),
        }

    @classmethod
    def from_vector(cls, vec: np.ndarray | list[float]) -> "SearchParams":
        return cls(
            w_hop=float(vec[0]),
            w_rel=float(vec[1]),
            w_heur=float(vec[2]),
            c_puct=float(vec[3]),
            alpha_cal=float(vec[4]),
            gamma_contrast=float(vec[5]),
            beta_path=float(vec[6]),
            theta_abstain=float(vec[7]),
        )

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.w_hop,
                self.w_rel,
                self.w_heur,
                self.c_puct,
                self.alpha_cal,
                self.gamma_contrast,
                self.beta_path,
                self.theta_abstain,
            ],
            dtype=np.float64,
        )


@dataclass
class ReasoningPath:
    start_entity: str
    end_entity: str
    edges: list[Triple]
    search_score: float = 0.0
    semantic_score: float = 0.0
    contrastive_score: float = 0.0
    final_score: float = 0.0
    source_method: str = "hybrid"

    @property
    def hop_count(self) -> int:
        return len(self.edges)

    @property
    def relation_chain(self) -> list[str]:
        return [e.relation for e in self.edges]

    def signature(self) -> tuple[tuple[str, str, str], ...]:
        return tuple((e.head, e.relation, e.tail) for e in self.edges)

    def to_text(self) -> str:
        if not self.edges:
            return self.start_entity
        parts = [self.edges[0].head]
        for e in self.edges:
            rel = e.relation.replace("_inv", "(逆)")
            parts.append(f"--[{rel}]--> {e.tail}")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_entity": self.start_entity,
            "end_entity": self.end_entity,
            "hop_count": self.hop_count,
            "edges": [e.to_dict() for e in self.edges],
            "text": self.to_text(),
            "search_score": round(float(self.search_score), 4),
            "semantic_score": round(float(self.semantic_score), 4),
            "contrastive_score": round(float(self.contrastive_score), 4),
            "final_score": round(float(self.final_score), 4),
            "source_method": self.source_method,
        }


@dataclass
class SearchResult:
    paths: list[ReasoningPath]
    expanded_nodes: int
    explored_edges: int
    latency_ms: float
    search_trace: list[dict[str, Any]] = field(default_factory=list)


class _MCTSNode:
    __slots__ = (
        "entity",
        "edges",
        "parent",
        "prior",
        "visits",
        "total_value",
        "children",
        "is_expanded",
    )

    def __init__(
        self,
        entity: str,
        edges: list[Triple],
        parent: "_MCTSNode | None" = None,
        prior: float = 1.0,
    ) -> None:
        self.entity = entity
        self.edges = edges
        self.parent = parent
        self.prior = prior
        self.visits = 0
        self.total_value = 0.0
        self.children: list[_MCTSNode] = []
        self.is_expanded = False

    @property
    def q_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0

    def puct(self, c_puct: float) -> float:
        parent_visits = self.parent.visits if self.parent else 1
        u = c_puct * self.prior * math.sqrt(parent_visits + 1.0) / (1.0 + self.visits)
        return self.q_value + u


class HybridPathSearcher:
    """Implements BFS, Dense-RAG, A*, MCTS, and Hybrid A*+MCTS path search over KG."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        entity_embs: np.ndarray,
        relation_embs: np.ndarray,
        triple_embs: np.ndarray | None = None,
    ) -> None:
        self.kg = kg
        self.entity_embs = entity_embs
        self.relation_embs = relation_embs
        self.triple_embs = triple_embs

    def update_embeddings(
        self,
        entity_embs: np.ndarray,
        relation_embs: np.ndarray,
        triple_embs: np.ndarray | None = None,
    ) -> None:
        self.entity_embs = entity_embs
        self.relation_embs = relation_embs
        if triple_embs is not None:
            self.triple_embs = triple_embs

    def _relation_sim(self, q_vec: np.ndarray, relation: str) -> float:
        rid = self.kg.relation_to_id.get(relation)
        if rid is None:
            return 0.0
        return float(np.dot(q_vec, self.relation_embs[rid]))

    def _entity_sim(self, q_vec: np.ndarray, entity: str) -> float:
        eid = self.kg.entity_to_id.get(entity)
        if eid is None:
            return 0.0
        return float(np.dot(q_vec, self.entity_embs[eid]))

    def _residual_query(self, q_vec: np.ndarray, edges: list[Triple]) -> np.ndarray:
        """Compute hop-aware residual query vector after consuming traversed relations."""
        if not edges:
            return q_vec
        consumed = np.zeros_like(q_vec)
        for e in edges:
            rid = self.kg.relation_to_id.get(e.relation)
            if rid is not None:
                consumed += self.relation_embs[rid]
        consumed /= max(len(edges), 1)
        rem = q_vec - 0.35 * consumed
        norm = float(np.linalg.norm(rem))
        return rem / norm if norm > 1e-8 else q_vec

    def _score_path(
        self,
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        edges: list[Triple],
        params: SearchParams,
        target_hops: int | None = None,
    ) -> tuple[float, float]:
        """Compute (search_score, semantic_score) for a candidate reasoning path."""
        if not edges:
            return 0.0, 0.0

        # Stepwise residual relation alignment
        rel_sims: list[float] = []
        rel_vecs: list[np.ndarray] = []
        running_q = q_vec
        for idx, e in enumerate(edges):
            sim = self._relation_sim(running_q, e.relation)
            rel_sims.append(sim)
            rid = self.kg.relation_to_id.get(e.relation)
            if rid is not None:
                rel_vecs.append(self.relation_embs[rid])
            running_q = self._residual_query(q_vec, edges[: idx + 1])

        mean_rel_sim = float(np.mean(rel_sims))
        # Path-level compositional relation embedding alignment
        if rel_vecs:
            comp_rel = np.mean(rel_vecs, axis=0)
            comp_rel = comp_rel / max(float(np.linalg.norm(comp_rel)), 1e-8)
            comp_sim = float(np.dot(q_vec, comp_rel))
        else:
            comp_sim = mean_rel_sim

        # Endpoint semantic affinity (benefits directly from few-shot calibration!)
        end_sim = self._entity_sim(q_ent_vec, edges[-1].tail)
        # Avoid trivial back-and-forth cycles (A -> r -> B -> r_inv -> A)
        cycle_penalty = 0.0
        visited_ents = [edges[0].head] + [e.tail for e in edges]
        if len(set(visited_ents)) < len(visited_ents):
            cycle_penalty = 0.45

        # Hop parsimony / expected hop alignment
        hop_pen = params.w_hop * (len(edges) - 1) * 0.25
        if target_hops is not None:
            hop_pen += 0.08 * abs(len(edges) - target_hops)

        semantic_score = (
            params.beta_path * (0.55 * mean_rel_sim + 0.45 * comp_sim)
            + (1.0 - params.beta_path) * end_sim
        )
        search_score = semantic_score - hop_pen - cycle_penalty
        return float(search_score), float(semantic_score)

    def _heuristic_h(
        self,
        entity: str,
        edges: list[Triple],
        q_vec: np.ndarray,
        max_hops: int,
        params: SearchParams,
    ) -> float:
        """Admissible-style semantic heuristic estimating minimum remaining cost."""
        rem_hops = max(0, max_hops - len(edges))
        if rem_hops == 0:
            return 0.0
        q_rem = self._residual_query(q_vec, edges)
        nbrs = self.kg.neighbors(entity, allow_inverse=True)
        if not nbrs:
            return params.w_heur * rem_hops
        # Group by unique relation types for O(|R_local|) evaluation
        best_sim = -1.0
        seen_rels: set[str] = set()
        for t in nbrs:
            if t.relation in seen_rels:
                continue
            seen_rels.add(t.relation)
            s = self._relation_sim(q_rem, t.relation)
            if s > best_sim:
                best_sim = s
        best_sim = max(0.0, min(1.0, (best_sim + 1.0) * 0.5))
        return params.w_heur * (1.0 - best_sim) * (0.65 + 0.35 * (rem_hops - 1))

    def _prioritized_neighbors(
        self,
        entity: str,
        edges: list[Triple],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        branch_limit: int,
    ) -> list[tuple[Triple, float]]:
        """Vectorized neighbor ranking by residual relation + calibrated entity score."""
        visited = {edges[0].head} | {e.tail for e in edges} if edges else {entity}
        q_rem = self._residual_query(q_vec, edges)
        nbrs = self.kg.neighbors(entity, allow_inverse=True)
        if not nbrs:
            return []

        # Cap fan-out scan on extreme hubs while keeping deterministic coverage
        filtered = [t for t in nbrs[:80] if t.tail not in visited]
        if not filtered:
            return []

        r_ids = np.array([self.kg.relation_to_id[t.relation] for t in filtered], dtype=np.int32)
        e_ids = np.array([self.kg.entity_to_id[t.tail] for t in filtered], dtype=np.int32)
        inv_bias = np.array([-0.015 if t.is_inverse else 0.0 for t in filtered], dtype=np.float32)

        r_sims = self.relation_embs[r_ids] @ q_rem
        e_sims = self.entity_embs[e_ids] @ q_ent_vec
        scores = 0.72 * r_sims + 0.28 * e_sims + inv_bias

        if len(filtered) > branch_limit:
            top_idx = np.argpartition(-scores, branch_limit)[:branch_limit]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
        else:
            top_idx = np.argsort(-scores)
        return [(filtered[int(i)], float(scores[int(i)])) for i in top_idx]

    # ------------------------------------------------------------------
    # Search Mode 1: Uninformed BFS Baseline
    # ------------------------------------------------------------------
    def search_bfs(
        self,
        start_entities: list[str],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        params: SearchParams,
        max_hops: int = 3,
        max_expansions: int = 120,
        top_k: int = 15,
    ) -> SearchResult:
        t0 = time.perf_counter()
        queue: list[tuple[str, list[Triple]]] = [(e, []) for e in start_entities]
        candidates: dict[tuple[tuple[str, str, str], ...], ReasoningPath] = {}
        expanded = 0
        explored_edges = 0
        trace: list[dict[str, Any]] = []

        idx = 0
        while idx < len(queue) and expanded < max_expansions:
            ent, path = queue[idx]
            idx += 1
            expanded += 1
            if len(trace) < 24:
                trace.append({"step": expanded, "algo": "BFS", "node": ent, "depth": len(path)})
            if len(path) >= max_hops:
                continue
            visited = {path[0].head} | {e.tail for e in path} if path else {ent}
            for edge in self.kg.neighbors(ent, allow_inverse=True)[:10]:
                explored_edges += 1
                if edge.tail in visited:
                    continue
                new_path = path + [edge]
                s_score, sem_score = self._score_path(q_vec, q_ent_vec, new_path, params)
                rp = ReasoningPath(
                    start_entity=new_path[0].head,
                    end_entity=edge.tail,
                    edges=new_path,
                    search_score=s_score,
                    semantic_score=sem_score,
                    final_score=s_score,
                    source_method="bfs",
                )
                candidates[rp.signature()] = rp
                if len(new_path) < max_hops and len(queue) < max_expansions * 3:
                    queue.append((edge.tail, new_path))

        ranked = sorted(candidates.values(), key=lambda p: -p.final_score)[:top_k]
        return SearchResult(
            paths=ranked,
            expanded_nodes=expanded,
            explored_edges=explored_edges,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            search_trace=trace,
        )

    # ------------------------------------------------------------------
    # Search Mode 2: Dense-RAG Baseline (No Multi-Hop Graph Search)
    # ------------------------------------------------------------------
    def search_dense_rag(
        self,
        start_entities: list[str],
        q_vec: np.ndarray,
        top_k: int = 15,
    ) -> SearchResult:
        t0 = time.perf_counter()
        if self.triple_embs is None or len(self.kg.triples) == 0:
            return SearchResult([], 0, 0, (time.perf_counter() - t0) * 1000.0)

        sims = self.triple_embs @ q_vec
        # Boost slightly if triple mentions a linked start entity
        start_set = set(start_entities)
        top_indices = np.argsort(-sims)[: max(top_k * 3, 40)]
        paths: list[ReasoningPath] = []
        for tidx in top_indices:
            t = self.kg.triples[int(tidx)]
            base_sim = float(sims[int(tidx)])
            bonus = 0.08 if (t.head in start_set or t.tail in start_set) else 0.0
            score = base_sim + bonus
            # Orient triple so linked entity is start if possible
            if t.tail in start_set and t.head not in start_set:
                edge = Triple(t.tail, f"{t.relation}_inv", t.head, is_inverse=True)
            else:
                edge = t
            paths.append(
                ReasoningPath(
                    start_entity=edge.head,
                    end_entity=edge.tail,
                    edges=[edge],
                    search_score=score,
                    semantic_score=base_sim,
                    final_score=score,
                    source_method="dense_rag",
                )
            )
        paths.sort(key=lambda p: -p.final_score)
        return SearchResult(
            paths=paths[:top_k],
            expanded_nodes=len(top_indices),
            explored_edges=len(self.kg.triples),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            search_trace=[{"step": 1, "algo": "DenseRAG", "node": "VectorIndex", "depth": 1}],
        )

    # ------------------------------------------------------------------
    # Search Mode 3: Semantic A* Heuristic Search
    # ------------------------------------------------------------------
    def search_astar(
        self,
        start_entities: list[str],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        params: SearchParams,
        max_hops: int = 3,
        max_expansions: int = 42,
        branch_limit: int = 10,
        top_k: int = 18,
    ) -> tuple[SearchResult, list[tuple[str, list[Triple], float]]]:
        t0 = time.perf_counter()
        pq: list[tuple[float, int, float, str, list[Triple]]] = []
        counter = 0
        for e in start_entities:
            h0 = self._heuristic_h(e, [], q_vec, max_hops, params)
            heapq.heappush(pq, (h0, counter, 0.0, e, []))
            counter += 1

        candidates: dict[tuple[tuple[str, str, str], ...], ReasoningPath] = {}
        high_entropy_frontiers: list[tuple[str, list[Triple], float]] = []
        expanded = 0
        explored_edges = 0
        trace: list[dict[str, Any]] = []

        while pq and expanded < max_expansions:
            f_val, _, g_val, ent, path = heapq.heappop(pq)
            expanded += 1
            if len(trace) < 30:
                trace.append(
                    {
                        "step": expanded,
                        "algo": "A*",
                        "node": ent,
                        "depth": len(path),
                        "f": round(float(f_val), 4),
                        "g": round(float(g_val), 4),
                    }
                )

            if len(path) >= max_hops:
                continue

            ranked_nbrs = self._prioritized_neighbors(
                ent, path, q_vec, q_ent_vec, branch_limit=branch_limit
            )
            explored_edges += len(ranked_nbrs)

            # Track branching entropy to identify ambiguous states for MCTS refinement
            if len(ranked_nbrs) >= 3 and len(path) < max_hops:
                scores_arr = np.array([s for _, s in ranked_nbrs[:6]], dtype=np.float64)
                probs = np.exp((scores_arr - scores_arr.max()) * 5.0)
                probs /= probs.sum()
                entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
                high_entropy_frontiers.append((ent, path, entropy))

            for edge, step_aff in ranked_nbrs:
                new_path = path + [edge]
                norm_aff = max(0.0, min(1.0, (step_aff + 1.0) * 0.5))
                step_cost = params.w_hop + params.w_rel * (1.0 - norm_aff)
                new_g = g_val + step_cost
                h_val = self._heuristic_h(edge.tail, new_path, q_vec, max_hops, params)
                new_f = new_g + h_val

                s_score, sem_score = self._score_path(q_vec, q_ent_vec, new_path, params)
                rp = ReasoningPath(
                    start_entity=new_path[0].head,
                    end_entity=edge.tail,
                    edges=new_path,
                    search_score=s_score,
                    semantic_score=sem_score,
                    final_score=s_score,
                    source_method="astar",
                )
                sig = rp.signature()
                if sig not in candidates or rp.final_score > candidates[sig].final_score:
                    candidates[sig] = rp

                if len(new_path) < max_hops:
                    heapq.heappush(pq, (new_f, counter, new_g, edge.tail, new_path))
                    counter += 1

        ranked = sorted(candidates.values(), key=lambda p: -p.final_score)[:top_k]
        high_entropy_frontiers.sort(key=lambda x: -x[2])
        res = SearchResult(
            paths=ranked,
            expanded_nodes=expanded,
            explored_edges=explored_edges,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            search_trace=trace,
        )
        return res, high_entropy_frontiers[:4]

    # ------------------------------------------------------------------
    # Search Mode 4: Monte Carlo Tree Search (MCTS) with Semantic PUCT
    # ------------------------------------------------------------------
    def search_mcts(
        self,
        seed_states: list[tuple[str, list[Triple]]],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        params: SearchParams,
        max_hops: int = 3,
        simulations: int = 36,
        branch_limit: int = 8,
        top_k: int = 18,
        source_label: str = "mcts",
    ) -> SearchResult:
        t0 = time.perf_counter()
        if not seed_states:
            return SearchResult([], 0, 0, 0.0)

        roots = [_MCTSNode(entity=e, edges=list(p), prior=1.0) for e, p in seed_states]
        candidates: dict[tuple[tuple[str, str, str], ...], ReasoningPath] = {}
        expanded = 0
        explored_edges = 0
        trace: list[dict[str, Any]] = []

        rng = np.random.default_rng(42)

        for sim_idx in range(simulations):
            root = roots[sim_idx % len(roots)]
            node = root

            # 1. Selection via PUCT
            while node.is_expanded and node.children and len(node.edges) < max_hops:
                node = max(node.children, key=lambda c: c.puct(params.c_puct))

            # 2. Expansion
            if not node.is_expanded and len(node.edges) < max_hops:
                nbrs = self._prioritized_neighbors(
                    node.entity, node.edges, q_vec, q_ent_vec, branch_limit=branch_limit
                )
                explored_edges += len(nbrs)
                if nbrs:
                    scores = np.array([s for _, s in nbrs], dtype=np.float64)
                    priors = np.exp((scores - scores.max()) * 4.5)
                    priors /= priors.sum()
                    for (edge, _), prior in zip(nbrs, priors):
                        child_edges = node.edges + [edge]
                        child = _MCTSNode(
                            entity=edge.tail,
                            edges=child_edges,
                            parent=node,
                            prior=float(prior),
                        )
                        node.children.append(child)
                        s_score, sem_score = self._score_path(
                            q_vec, q_ent_vec, child_edges, params
                        )
                        rp = ReasoningPath(
                            start_entity=child_edges[0].head,
                            end_entity=edge.tail,
                            edges=child_edges,
                            search_score=s_score,
                            semantic_score=sem_score,
                            final_score=s_score,
                            source_method=source_label,
                        )
                        sig = rp.signature()
                        if sig not in candidates or rp.final_score > candidates[sig].final_score:
                            candidates[sig] = rp
                node.is_expanded = True
                expanded += 1
                if len(trace) < 30:
                    trace.append(
                        {
                            "step": sim_idx + 1,
                            "algo": "MCTS",
                            "node": node.entity,
                            "depth": len(node.edges),
                            "visits": node.visits,
                        }
                    )
                if node.children:
                    # Select best unvisited child for rollout
                    node = node.children[0]

            # 3. Guided Rollout (up to max_hops)
            rollout_entity = node.entity
            rollout_edges = list(node.edges)
            best_reward = (
                self._score_path(q_vec, q_ent_vec, rollout_edges, params)[0]
                if rollout_edges
                else 0.0
            )
            while len(rollout_edges) < max_hops:
                nbrs = self._prioritized_neighbors(
                    rollout_entity, rollout_edges, q_vec, q_ent_vec, branch_limit=5
                )
                explored_edges += len(nbrs)
                if not nbrs:
                    break
                scores = np.array([s for _, s in nbrs], dtype=np.float64)
                probs = np.exp((scores - scores.max()) * 5.0)
                probs /= probs.sum()
                chosen_i = int(rng.choice(len(nbrs), p=probs))
                edge = nbrs[chosen_i][0]
                rollout_edges = rollout_edges + [edge]
                rollout_entity = edge.tail

                s_score, sem_score = self._score_path(q_vec, q_ent_vec, rollout_edges, params)
                if s_score > best_reward:
                    best_reward = s_score
                rp = ReasoningPath(
                    start_entity=rollout_edges[0].head,
                    end_entity=edge.tail,
                    edges=list(rollout_edges),
                    search_score=s_score,
                    semantic_score=sem_score,
                    final_score=s_score,
                    source_method=source_label,
                )
                sig = rp.signature()
                if sig not in candidates or rp.final_score > candidates[sig].final_score:
                    candidates[sig] = rp

            # 4. Backpropagation
            cur: _MCTSNode | None = node
            while cur is not None:
                cur.visits += 1
                cur.total_value += best_reward
                cur = cur.parent

        ranked = sorted(candidates.values(), key=lambda p: -p.final_score)[:top_k]
        return SearchResult(
            paths=ranked,
            expanded_nodes=expanded,
            explored_edges=explored_edges,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            search_trace=trace,
        )

    # ------------------------------------------------------------------
    # Search Mode 5: Hybrid A* + MCTS (Proposed Core Search Engine)
    # ------------------------------------------------------------------
    def search_hybrid(
        self,
        start_entities: list[str],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        params: SearchParams,
        max_hops: int = 3,
        astar_expansions: int = 36,
        mcts_simulations: int = 32,
        top_k: int = 20,
    ) -> SearchResult:
        t0 = time.perf_counter()
        # Stage 1: A* heuristic corridor search
        astar_res, frontiers = self.search_astar(
            start_entities=start_entities,
            q_vec=q_vec,
            q_ent_vec=q_ent_vec,
            params=params,
            max_hops=max_hops,
            max_expansions=astar_expansions,
            branch_limit=12,
            top_k=top_k,
        )

        # Stage 2: Seed MCTS from high-entropy frontiers + top A* intermediate states
        seeds: list[tuple[str, list[Triple]]] = [(e, []) for e in start_entities[:2]]
        for ent, path, _ in frontiers[:3]:
            if len(path) < max_hops:
                seeds.append((ent, path))
        for p in astar_res.paths[:4]:
            if p.hop_count < max_hops:
                seeds.append((p.end_entity, p.edges))

        mcts_res = self.search_mcts(
            seed_states=seeds[:6],
            q_vec=q_vec,
            q_ent_vec=q_ent_vec,
            params=params,
            max_hops=max_hops,
            simulations=mcts_simulations,
            branch_limit=10,
            top_k=top_k,
            source_label="hybrid_mcts",
        )

        # Merge & deduplicate; paths discovered by BOTH A* and MCTS gain consensus boost
        merged: dict[tuple[tuple[str, str, str], ...], ReasoningPath] = {}
        astar_sigs = {p.signature() for p in astar_res.paths}
        mcts_sigs = {p.signature() for p in mcts_res.paths}

        for p in astar_res.paths + mcts_res.paths:
            sig = p.signature()
            in_both = sig in astar_sigs and sig in mcts_sigs
            boost = 0.055 if in_both else 0.0
            cand = ReasoningPath(
                start_entity=p.start_entity,
                end_entity=p.end_entity,
                edges=p.edges,
                search_score=p.search_score + boost,
                semantic_score=p.semantic_score,
                contrastive_score=p.contrastive_score,
                final_score=p.final_score + boost,
                source_method="hybrid_consensus" if in_both else p.source_method,
            )
            if sig not in merged or cand.final_score > merged[sig].final_score:
                merged[sig] = cand

        ranked = sorted(merged.values(), key=lambda p: -p.final_score)[:top_k]
        return SearchResult(
            paths=ranked,
            expanded_nodes=astar_res.expanded_nodes + mcts_res.expanded_nodes,
            explored_edges=astar_res.explored_edges + mcts_res.explored_edges,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            search_trace=(astar_res.search_trace[:16] + mcts_res.search_trace[:16]),
        )

    def search(
        self,
        mode: str,
        start_entities: list[str],
        q_vec: np.ndarray,
        q_ent_vec: np.ndarray,
        params: SearchParams,
        max_hops: int = 3,
        top_k: int = 20,
    ) -> SearchResult:
        if mode == "bfs":
            return self.search_bfs(start_entities, q_vec, q_ent_vec, params, max_hops=max_hops, top_k=top_k)
        if mode == "dense_rag":
            return self.search_dense_rag(start_entities, q_vec, top_k=top_k)
        if mode == "astar":
            res, _ = self.search_astar(start_entities, q_vec, q_ent_vec, params, max_hops=max_hops, top_k=top_k)
            return res
        if mode == "mcts":
            seeds = [(e, []) for e in start_entities]
            return self.search_mcts(seeds, q_vec, q_ent_vec, params, max_hops=max_hops, top_k=top_k)
        return self.search_hybrid(start_entities, q_vec, q_ent_vec, params, max_hops=max_hops, top_k=top_k)
