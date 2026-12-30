"""Genetic Algorithm (GA) Multi-Objective Optimizer for Hybrid KG Search & Hallucination Control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .search import SearchParams


@dataclass
class GeneBounds:
    name: str
    low: float
    high: float


CHROMOSOME_BOUNDS: list[GeneBounds] = [
    GeneBounds("w_hop", 0.05, 0.55),
    GeneBounds("w_rel", 0.35, 1.25),
    GeneBounds("w_heur", 0.20, 1.20),
    GeneBounds("c_puct", 0.50, 2.40),
    GeneBounds("alpha_cal", 0.10, 0.65),
    GeneBounds("gamma_contrast", 0.25, 0.85),
    GeneBounds("beta_path", 0.35, 0.90),
    GeneBounds("theta_abstain", 0.28, 0.68),
]


class GeneticHyperOptimizer:
    """Real-coded Genetic Algorithm with tournament selection, BLX-alpha crossover & elitism."""

    def __init__(
        self,
        pop_size: int = 16,
        generations: int = 12,
        crossover_rate: float = 0.82,
        mutation_rate: float = 0.25,
        mutation_sigma: float = 0.14,
        elite_count: int = 2,
        seed: int = 42,
    ) -> None:
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elite_count = elite_count
        self.rng = np.random.default_rng(seed)

        self.lows = np.array([b.low for b in CHROMOSOME_BOUNDS], dtype=np.float64)
        self.highs = np.array([b.high for b in CHROMOSOME_BOUNDS], dtype=np.float64)
        self.spans = self.highs - self.lows

    def _clip(self, chrom: np.ndarray) -> np.ndarray:
        return np.clip(chrom, self.lows, self.highs)

    def _init_population(self, seed_params: SearchParams | None = None) -> np.ndarray:
        pop = self.lows + self.rng.random((self.pop_size, len(CHROMOSOME_BOUNDS))) * self.spans
        if seed_params is not None:
            pop[0] = self._clip(seed_params.to_vector())
        return pop

    def _tournament_select(self, pop: np.ndarray, fitness: np.ndarray, k: int = 3) -> np.ndarray:
        idxs = self.rng.choice(len(pop), size=min(k, len(pop)), replace=False)
        best_i = idxs[int(np.argmax(fitness[idxs]))]
        return pop[best_i].copy()

    def _blx_crossover(self, p1: np.ndarray, p2: np.ndarray, alpha: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.crossover_rate:
            return p1.copy(), p2.copy()
        d = np.abs(p1 - p2)
        c_low = np.minimum(p1, p2) - alpha * d
        c_high = np.maximum(p1, p2) + alpha * d
        c1 = self._clip(c_low + self.rng.random(len(p1)) * (c_high - c_low))
        c2 = self._clip(c_low + self.rng.random(len(p1)) * (c_high - c_low))
        return c1, c2

    def _mutate(self, chrom: np.ndarray, progress: float) -> np.ndarray:
        # Adaptive mutation scale decays smoothly across generations
        sigma = self.mutation_sigma * (1.0 - 0.55 * progress)
        mask = self.rng.random(len(chrom)) < self.mutation_rate
        noise = self.rng.normal(0.0, sigma, size=len(chrom)) * self.spans
        mutated = chrom + mask * noise
        return self._clip(mutated)

    def optimize(
        self,
        eval_fn: Callable[[SearchParams], dict[str, float]],
        seed_params: SearchParams | None = None,
    ) -> tuple[SearchParams, list[dict[str, Any]]]:
        """Run GA optimization and return (best_params, generation_history)."""
        pop = self._init_population(seed_params)
        history: list[dict[str, Any]] = []
        best_overall_fit = -1e9
        best_overall_chrom = pop[0].copy()
        best_overall_metrics: dict[str, float] = {}

        for gen in range(1, self.generations + 1):
            progress = (gen - 1) / max(self.generations - 1, 1)
            fitness = np.zeros(self.pop_size, dtype=np.float64)
            gen_metrics: list[dict[str, float]] = []

            for i in range(self.pop_size):
                params = SearchParams.from_vector(pop[i])
                m = eval_fn(params)
                fit = float(m["fitness"])
                fitness[i] = fit
                gen_metrics.append(m)
                if fit > best_overall_fit:
                    best_overall_fit = fit
                    best_overall_chrom = pop[i].copy()
                    best_overall_metrics = dict(m)

            best_idx = int(np.argmax(fitness))
            history.append(
                {
                    "generation": gen,
                    "best_fitness": round(float(best_overall_fit), 4),
                    "gen_best_fitness": round(float(fitness[best_idx]), 4),
                    "mean_fitness": round(float(np.mean(fitness)), 4),
                    "std_fitness": round(float(np.std(fitness)), 4),
                    "best_hits1": round(float(best_overall_metrics.get("hits1", 0.0)), 4),
                    "best_f1": round(float(best_overall_metrics.get("f1", 0.0)), 4),
                    "best_hallucination_rate": round(
                        float(best_overall_metrics.get("hallucination_rate", 0.0)), 4
                    ),
                    "best_params": SearchParams.from_vector(best_overall_chrom).to_dict(),
                }
            )

            # Construct next generation with elitism
            elite_indices = np.argsort(-fitness)[: self.elite_count]
            next_pop: list[np.ndarray] = [pop[int(ei)].copy() for ei in elite_indices]

            while len(next_pop) < self.pop_size:
                p1 = self._tournament_select(pop, fitness)
                p2 = self._tournament_select(pop, fitness)
                c1, c2 = self._blx_crossover(p1, p2)
                next_pop.append(self._mutate(c1, progress))
                if len(next_pop) < self.pop_size:
                    next_pop.append(self._mutate(c2, progress))

            pop = np.stack(next_pop, axis=0)

        return SearchParams.from_vector(best_overall_chrom), history
