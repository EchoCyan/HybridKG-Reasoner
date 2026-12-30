import type {
  CompareResponse,
  DatasetInfo,
  ExperimentBundle,
  HealthResponse,
  ReasonResponse,
  SubgraphPayload,
} from "./types";

const API_BASE = "/api";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`API ${resp.status}: ${text}`);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthResponse>("/health"),
  datasets: () => jsonFetch<{ datasets: DatasetInfo[] }>("/datasets"),
  graphOverview: (dataset: string, maxNodes = 75) =>
    jsonFetch<{ dataset: string; subgraph: SubgraphPayload }>(
      `/graph/overview?dataset=${encodeURIComponent(dataset)}&max_nodes=${maxNodes}`
    ),
  reason: (payload: Record<string, unknown>) =>
    jsonFetch<ReasonResponse>("/reason", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compare: (payload: Record<string, unknown>) =>
    jsonFetch<CompareResponse>("/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  experiments: () => jsonFetch<ExperimentBundle>("/experiments"),
};
