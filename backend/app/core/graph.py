"""Knowledge Graph storage, indexing, and subgraph extraction utilities."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import networkx as nx


@dataclass(frozen=True)
class Triple:
    head: str
    relation: str
    tail: str
    is_inverse: bool = False

    def to_text(self) -> str:
        rel_clean = self.relation.replace("_inv", " (逆向)").replace("_", " ")
        return f"{self.head} --[{rel_clean}]--> {self.tail}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "is_inverse": self.is_inverse,
        }


@dataclass
class KnowledgeGraph:
    """Directed multi-relational knowledge graph with fast adjacency and degree indexing."""

    name: str
    language: str = "zh"
    triples: list[Triple] = field(default_factory=list)
    entity_types: dict[str, str] = field(default_factory=dict)
    entity_descriptions: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.adj: dict[str, list[Triple]] = defaultdict(list)
        self.out_adj: dict[str, list[Triple]] = defaultdict(list)
        self.in_adj: dict[str, list[Triple]] = defaultdict(list)
        self.entities: list[str] = []
        self.entity_to_id: dict[str, int] = {}
        self.relations: list[str] = []
        self.relation_to_id: dict[str, int] = {}
        self.entity_degree: dict[str, int] = defaultdict(int)
        self.relation_entities: dict[str, set[str]] = defaultdict(set)
        self.entity_relations: dict[str, set[str]] = defaultdict(set)
        self._build_indices()

    def _build_indices(self) -> None:
        entity_set: set[str] = set()
        relation_set: set[str] = set()
        for t in self.triples:
            entity_set.add(t.head)
            entity_set.add(t.tail)
            relation_set.add(t.relation)
            inv_rel = f"{t.relation}_inv"
            relation_set.add(inv_rel)

            self.graph.add_edge(t.head, t.tail, relation=t.relation)
            self.out_adj[t.head].append(t)
            self.in_adj[t.tail].append(t)

            # Bidirectional traversal edges (forward + inverse)
            self.adj[t.head].append(t)
            inv_triple = Triple(t.tail, inv_rel, t.head, is_inverse=True)
            self.adj[t.tail].append(inv_triple)

            self.entity_degree[t.head] += 1
            self.entity_degree[t.tail] += 1
            self.relation_entities[t.relation].add(t.head)
            self.relation_entities[inv_rel].add(t.tail)
            self.entity_relations[t.head].add(t.relation)
            self.entity_relations[t.tail].add(inv_rel)

        self.entities = sorted(entity_set)
        self.entity_to_id = {e: i for i, e in enumerate(self.entities)}
        self.relations = sorted(relation_set)
        self.relation_to_id = {r: i for i, r in enumerate(self.relations)}

    @property
    def num_entities(self) -> int:
        return len(self.entities)

    @property
    def num_relations(self) -> int:
        return len([r for r in self.relations if not r.endswith("_inv")])

    @property
    def num_triples(self) -> int:
        return len(self.triples)

    def neighbors(self, entity: str, allow_inverse: bool = True) -> list[Triple]:
        if allow_inverse:
            return self.adj.get(entity, [])
        return self.out_adj.get(entity, [])

    def get_long_tail_entities(self, max_degree: int = 3) -> set[str]:
        return {e for e, d in self.entity_degree.items() if d <= max_degree}

    def get_degree_stats(self) -> dict[str, Any]:
        degrees = [self.entity_degree[e] for e in self.entities]
        if not degrees:
            return {"min": 0, "max": 0, "mean": 0.0, "long_tail_ratio": 0.0}
        long_tail = sum(1 for d in degrees if d <= 3)
        return {
            "num_entities": self.num_entities,
            "num_relations": self.num_relations,
            "num_triples": self.num_triples,
            "min_degree": min(degrees),
            "max_degree": max(degrees),
            "mean_degree": round(sum(degrees) / len(degrees), 2),
            "long_tail_count": long_tail,
            "long_tail_ratio": round(long_tail / len(degrees), 4),
        }

    def extract_local_subgraph(
        self,
        center_entities: Iterable[str],
        highlight_edges: Iterable[Triple] = (),
        max_nodes: int = 60,
    ) -> dict[str, Any]:
        """Extract a compact ECharts-ready subgraph centered on reasoning paths."""
        centers = [e for e in center_entities if e in self.entity_to_id]
        highlight_set = {
            (t.head, t.relation, t.tail) for t in highlight_edges
        } | {
            (t.tail, t.relation.replace("_inv", ""), t.head)
            for t in highlight_edges
            if t.is_inverse
        }

        selected_nodes: list[str] = []
        seen: set[str] = set()

        def add_node(n: str) -> None:
            if n not in seen and len(selected_nodes) < max_nodes:
                seen.add(n)
                selected_nodes.append(n)

        for e in centers:
            add_node(e)
        for t in highlight_edges:
            add_node(t.head)
            add_node(t.tail)

        # Fill 1-hop context neighbors around highlighted/center entities
        frontier = list(selected_nodes)
        for node in frontier:
            if len(selected_nodes) >= max_nodes:
                break
            for edge in self.out_adj.get(node, [])[:6]:
                add_node(edge.tail)
            for edge in self.in_adj.get(node, [])[:4]:
                add_node(edge.head)

        nodes_payload = []
        for n in selected_nodes:
            deg = self.entity_degree.get(n, 1)
            nodes_payload.append(
                {
                    "id": n,
                    "name": n,
                    "category": self.entity_types.get(n, "Entity"),
                    "degree": deg,
                    "is_long_tail": deg <= 3,
                    "symbolSize": min(46, max(18, int(14 + 6 * math.log1p(deg)))),
                    "description": self.entity_descriptions.get(n, ""),
                }
            )

        edges_payload = []
        added_edges: set[tuple[str, str, str]] = set()
        for t in self.triples:
            if t.head in seen and t.tail in seen:
                key = (t.head, t.relation, t.tail)
                if key in added_edges:
                    continue
                added_edges.add(key)
                is_hl = key in highlight_set
                edges_payload.append(
                    {
                        "source": t.head,
                        "target": t.tail,
                        "relation": t.relation,
                        "highlighted": is_hl,
                    }
                )

        categories = sorted({n["category"] for n in nodes_payload})
        return {
            "nodes": nodes_payload,
            "edges": edges_payload,
            "categories": categories,
        }

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "language": self.language,
            "triples": [[t.head, t.relation, t.tail] for t in self.triples],
            "entity_types": self.entity_types,
            "entity_descriptions": self.entity_descriptions,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "KnowledgeGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        triples = [Triple(h, r, t) for h, r, t in data["triples"]]
        return cls(
            name=data["name"],
            language=data.get("language", "zh"),
            triples=triples,
            entity_types=data.get("entity_types", {}),
            entity_descriptions=data.get("entity_descriptions", {}),
        )
