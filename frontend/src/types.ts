export interface HealthResponse {
  status: string;
  cuda_available: boolean;
  device_name: string;
  embedding_model: string | null;
  local_llm_model: string | null;
  loaded_datasets: string[];
  experiments_ready: boolean;
}

export interface PresetQuestion {
  id: string;
  question: string;
  category: string;
  hops: number;
  answerable: boolean;
  is_long_tail: boolean;
  expected_answers: string[];
}

export interface DatasetInfo {
  key: string;
  name: string;
  language: string;
  stats: {
    num_entities: number;
    num_relations: number;
    num_triples: number;
    min_degree: number;
    max_degree: number;
    mean_degree: number;
    long_tail_count: number;
    long_tail_ratio: number;
  };
  ga_params: Record<string, number>;
  reranker_trained: boolean;
  presets: PresetQuestion[];
}

export interface GraphNode {
  id: string;
  name: string;
  category: string;
  degree: number;
  is_long_tail: boolean;
  symbolSize: number;
  description?: string;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
  highlighted: boolean;
}

export interface SubgraphPayload {
  nodes: GraphNode[];
  edges: GraphEdge[];
  categories: string[];
}

export interface ReasoningEdge {
  head: string;
  relation: string;
  tail: string;
  is_inverse: boolean;
}

export interface ReasoningPathItem {
  start_entity: string;
  end_entity: string;
  hop_count: number;
  edges: ReasoningEdge[];
  text: string;
  search_score: number;
  semantic_score: number;
  contrastive_score: number;
  final_score: number;
  source_method: string;
}

export interface HallucinationAudit {
  abstained: boolean;
  evidence_confidence: number;
  contrastive_margin: number;
  grounding_ratio: number;
  risk_level: "LOW" | "MEDIUM" | "HIGH";
  hallucination_blocked: boolean;
  audit_notes: string[];
}

export interface ReasonResponse {
  question: string;
  dataset: string;
  linked_entities: { entity: string; score: number }[];
  answer_entities: string[];
  answer_text: string;
  backend_used: string;
  paths: ReasoningPathItem[];
  hallucination_audit: HallucinationAudit;
  search_stats: {
    mode: string;
    expanded_nodes: number;
    explored_edges: number;
    search_latency_ms: number;
    total_latency_ms: number;
    search_trace: Record<string, unknown>[];
  };
  config_used: Record<string, unknown>;
  subgraph: SubgraphPayload | null;
}

export interface CompareResponse {
  question: string;
  dataset: string;
  baseline: ReasonResponse;
  hybrid_full: ReasonResponse;
}

export interface AblationRow {
  key: string;
  label: string;
  hits1: number;
  hits3: number;
  mrr: number;
  f1: number;
  hop1_hits1: number;
  hop2_hits1: number;
  hop3_hits1: number;
  long_tail_hits1: number;
  hallucination_rate: number;
  abstention_acc: number;
  safe_f1: number;
  false_abstention_rate: number;
  avg_latency_ms: number;
  avg_expanded_nodes: number;
  fitness: number;
}

export interface DatasetExperimentResult {
  dataset: string;
  dataset_key: string;
  stats: Record<string, unknown>;
  reranker_history: { epoch: number; loss: number; pair_acc: number }[];
  ga_best_params: Record<string, number>;
  ga_history: {
    generation: number;
    best_fitness: number;
    gen_best_fitness: number;
    mean_fitness: number;
    std_fitness: number;
    best_hits1: number;
    best_f1: number;
    best_hallucination_rate: number;
  }[];
  ablation_results: AblationRow[];
  threshold_sweep: {
    theta_abstain: number;
    hits1: number;
    hallucination_rate: number;
    false_abstention_rate: number;
    safe_f1: number;
  }[];
  calibration_diagnostics: {
    raw_anisotropy: number;
    calibrated_anisotropy: number;
    isotropy_gain: number;
    long_tail_mean_shift: number;
    high_degree_mean_shift: number;
    num_relation_prototypes: number;
    points: {
      entity: string;
      degree: number;
      is_long_tail: boolean;
      category: string;
      raw_x: number;
      raw_y: number;
      cal_x: number;
      cal_y: number;
      shift: number;
    }[];
  };
}

export interface ExperimentBundle {
  generated_at: string;
  device: string;
  embedding_model: string;
  total_runtime_sec: number;
  ai_scikg_zh: DatasetExperimentResult;
  webqsp_freebase: DatasetExperimentResult;
}
