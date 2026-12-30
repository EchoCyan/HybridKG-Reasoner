import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  GitBranch,
  Layers,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  SplitSquareHorizontal,
} from "lucide-react";
import { api } from "./api";
import { ExperimentsDashboard } from "./components/ExperimentsDashboard";
import { KnowledgeGraphChart } from "./components/KnowledgeGraphChart";
import type {
  CompareResponse,
  DatasetInfo,
  ExperimentBundle,
  HealthResponse,
  ReasonResponse,
  SubgraphPayload,
} from "./types";

type TabKey = "studio" | "compare" | "experiments";

export default function App() {
  const [tab, setTab] = useState<TabKey>("studio");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [datasetKey, setDatasetKey] = useState<string>("ai_scikg_zh");
  const [overviewGraph, setOverviewGraph] = useState<SubgraphPayload | null>(null);
  const [experiments, setExperiments] = useState<ExperimentBundle | null>(null);
  const [expLoading, setExpLoading] = useState(false);

  // Studio controls
  const [question, setQuestion] = useState<string>("RotatE所基于的前驱模型的提出者所属哪家研究机构？");
  const [searchMode, setSearchMode] = useState<string>("hybrid");
  const [useCalibration, setUseCalibration] = useState(true);
  const [useGaParams, setUseGaParams] = useState(true);
  const [useContrastiveRag, setUseContrastiveRag] = useState(true);
  const [useHallucinationGuard, setUseHallucinationGuard] = useState(true);
  const [llmMode, setLlmMode] = useState<string>("grounded_symbolic");
  const [apiBase, setApiBase] = useState<string>("https://api.openai.com/v1");
  const [apiKey, setApiKey] = useState<string>("");
  const [apiModel, setApiModel] = useState<string>("gpt-4o-mini");

  const [reasoning, setReasoning] = useState(false);
  const [result, setResult] = useState<ReasonResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Compare mode
  const [baselineMode, setBaselineMode] = useState<string>("dense_rag");
  const [comparing, setComparing] = useState(false);
  const [compareRes, setCompareRes] = useState<CompareResponse | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    api
      .datasets()
      .then((res) => {
        setDatasets(res.datasets);
        if (res.datasets.length > 0 && !res.datasets.some((d) => d.key === datasetKey)) {
          setDatasetKey(res.datasets[0].key);
        }
      })
      .catch((e) => setErrorMsg(String(e)));
  }, []);

  useEffect(() => {
    api
      .graphOverview(datasetKey, 75)
      .then((res) => setOverviewGraph(res.subgraph))
      .catch(() => {});
    const ds = datasets.find((d) => d.key === datasetKey);
    if (ds && ds.presets.length > 0) {
      const multi = ds.presets.find((p) => p.hops >= 2) ?? ds.presets[0];
      setQuestion(multi.question);
    }
    setResult(null);
    setCompareRes(null);
  }, [datasetKey, datasets.length]);

  useEffect(() => {
    if (tab === "experiments" && !experiments) {
      setExpLoading(true);
      api
        .experiments()
        .then(setExperiments)
        .catch(() => setExperiments(null))
        .finally(() => setExpLoading(false));
    }
  }, [tab, experiments]);

  const currentDataset = datasets.find((d) => d.key === datasetKey);

  async function handleRunReason(customQuestion?: string) {
    const q = (customQuestion ?? question).trim();
    if (!q) return;
    setReasoning(true);
    setErrorMsg(null);
    try {
      const payload: Record<string, unknown> = {
        dataset: datasetKey,
        question: q,
        search_mode: searchMode,
        use_calibration: useCalibration,
        use_ga_params: useGaParams,
        use_contrastive_rag: useContrastiveRag,
        use_hallucination_guard: useHallucinationGuard,
        llm_mode: llmMode,
        max_hops: 3,
        top_k: 8,
      };
      if (llmMode === "openai_api" && apiKey.trim()) {
        payload.api_config = {
          api_base: apiBase.trim(),
          api_key: apiKey.trim(),
          api_model: apiModel.trim(),
        };
      }
      const res = await api.reason(payload);
      setResult(res);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setReasoning(false);
    }
  }

  async function handleRunCompare(customQuestion?: string) {
    const q = (customQuestion ?? question).trim();
    if (!q) return;
    setComparing(true);
    setErrorMsg(null);
    try {
      const payload: Record<string, unknown> = {
        dataset: datasetKey,
        question: q,
        baseline_mode: baselineMode,
        llm_mode: llmMode,
      };
      if (llmMode === "openai_api" && apiKey.trim()) {
        payload.api_config = {
          api_base: apiBase.trim(),
          api_key: apiKey.trim(),
          api_model: apiModel.trim(),
        };
      }
      const res = await api.compare(payload);
      setCompareRes(res);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setComparing(false);
    }
  }

  const activeGraph = result?.subgraph ?? overviewGraph;
  const highlightEntities = result
    ? [...result.linked_entities.map((e) => e.entity), ...result.answer_entities.slice(0, 2)]
    : [];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-blue-500 to-indigo-600 shadow-lg shadow-blue-500/20">
              <GitBranch className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">
                HybridKG-Reasoner
              </h1>
              <p className="text-xs text-slate-400">
                A* / MCTS 混合搜索 · 遗传算法优化 · 小样本特征校准 · 对比式 RAG 幻觉抑制
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/90 p-1">
            {[
              { id: "studio" as TabKey, label: "多跳推理工作台", icon: Sparkles },
              { id: "compare" as TabKey, label: "基线 vs 完整对比", icon: SplitSquareHorizontal },
              { id: "experiments" as TabKey, label: "实验与收敛分析", icon: BarChart3 },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-blue-600 text-white shadow-sm"
                      : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="hidden items-center gap-2 text-xs xl:flex">
            <span className="flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-emerald-300">
              <Cpu className="h-3.5 w-3.5" />
              {health?.cuda_available ? health.device_name : "CPU Mode"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-5 py-6">
        {errorMsg && (
          <div className="mb-4 flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* ================= TAB 1: REASONING STUDIO ================= */}
        {tab === "studio" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Left Control Panel */}
            <aside className="space-y-4 lg:col-span-4">
              {/* Dataset Selector */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
                  1. 选择知识图谱数据集
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {datasets.map((ds) => (
                    <button
                      key={ds.key}
                      onClick={() => setDatasetKey(ds.key)}
                      className={`rounded-lg border px-3 py-2 text-left transition ${
                        datasetKey === ds.key
                          ? "border-blue-500 bg-blue-500/15 text-white"
                          : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
                      }`}
                    >
                      <div className="text-xs font-semibold">{ds.name}</div>
                      <div className="mt-0.5 text-[11px] text-slate-400">
                        {ds.stats.num_entities} 实体 · {ds.stats.num_triples} 三元组
                      </div>
                    </button>
                  ))}
                </div>
              </div>

              {/* Question Input + Presets */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
                  2. 输入多跳推理问题或点击预设样例
                </label>
                <textarea
                  rows={3}
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="输入自然语言多跳问题..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-blue-500 focus:outline-none"
                />
                <button
                  disabled={reasoning}
                  onClick={() => handleRunReason()}
                  className="mt-3 flex w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-blue-600 to-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-blue-600/20 transition hover:from-blue-500 hover:to-indigo-500 disabled:opacity-60"
                >
                  <Play className="h-4 w-4" />
                  {reasoning ? "多跳推理引擎运行中..." : "执行混合知识图谱推理"}
                </button>

                {currentDataset && currentDataset.presets.length > 0 && (
                  <div className="mt-3.5">
                    <div className="mb-1.5 text-[11px] font-medium text-slate-400">
                      快速测试样例（覆盖 1/2/3 跳与幻觉陷阱）：
                    </div>
                    <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                      {currentDataset.presets.map((p) => (
                        <button
                          key={p.id}
                          onClick={() => {
                            setQuestion(p.question);
                            handleRunReason(p.question);
                          }}
                          className="w-full rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-2 text-left text-xs text-slate-300 transition hover:border-blue-500/50 hover:bg-slate-900"
                        >
                          <div className="mb-0.5 flex items-center gap-1.5">
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                !p.answerable
                                  ? "bg-rose-500/20 text-rose-300"
                                  : p.hops === 3
                                  ? "bg-violet-500/20 text-violet-300"
                                  : p.hops === 2
                                  ? "bg-sky-500/20 text-sky-300"
                                  : "bg-emerald-500/20 text-emerald-300"
                              }`}
                            >
                              {!p.answerable ? "幻觉陷阱" : `${p.hops}-Hop`}
                            </span>
                            {p.is_long_tail && (
                              <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                                长尾小样本
                              </span>
                            )}
                          </div>
                          <div className="line-clamp-2">{p.question}</div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Algorithm & Ablation Controls */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
                <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  <Layers className="h-3.5 w-3.5" />
                  3. 搜索算法与模块消融开关
                </div>
                <div>
                  <label className="mb-1 block text-xs text-slate-400">路径搜索引擎</label>
                  <select
                    value={searchMode}
                    onChange={(e) => setSearchMode(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-blue-500 focus:outline-none"
                  >
                    <option value="hybrid">Hybrid (A* + MCTS 混合搜索 · 推荐)</option>
                    <option value="astar">A* 语义启发式搜索</option>
                    <option value="mcts">MCTS 蒙特卡洛树搜索</option>
                    <option value="bfs">BFS 无启发广度优先基线</option>
                    <option value="dense_rag">Dense-RAG 纯向量检索基线</option>
                  </select>
                </div>

                <div className="grid grid-cols-2 gap-2 pt-1 text-xs">
                  {[
                    { label: "小样本特征校准", val: useCalibration, set: setUseCalibration },
                    { label: "GA 最优超参数", val: useGaParams, set: setUseGaParams },
                    { label: "对比式 RAG 重排", val: useContrastiveRag, set: setUseContrastiveRag },
                    { label: "幻觉抑制门控", val: useHallucinationGuard, set: setUseHallucinationGuard },
                  ].map((sw) => (
                    <label
                      key={sw.label}
                      className={`flex cursor-pointer items-center justify-between rounded-lg border px-2.5 py-2 transition ${
                        sw.val
                          ? "border-blue-500/40 bg-blue-500/10 text-blue-200"
                          : "border-slate-800 bg-slate-950/60 text-slate-400"
                      }`}
                    >
                      <span>{sw.label}</span>
                      <input
                        type="checkbox"
                        checked={sw.val}
                        onChange={(e) => sw.set(e.target.checked)}
                        className="accent-blue-500"
                      />
                    </label>
                  ))}
                </div>

                <div className="border-t border-slate-800 pt-3">
                  <label className="mb-1 block text-xs text-slate-400">大模型语义引导与生成后端</label>
                  <select
                    value={llmMode}
                    onChange={(e) => setLlmMode(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                  >
                    <option value="grounded_symbolic">神经符号证据锚定引擎（零幻觉 / 极速离线）</option>
                    <option value="local_llm">本地 GPU 大模型（Qwen2.5-1.5B-Instruct）</option>
                    <option value="openai_api">外部 OpenAI 兼容 API（DeepSeek / 通义 / GPT）</option>
                  </select>

                  {llmMode === "openai_api" && (
                    <div className="mt-2.5 space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                      <input
                        value={apiBase}
                        onChange={(e) => setApiBase(e.target.value)}
                        placeholder="API Base URL (e.g. https://api.deepseek.com/v1)"
                        className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                      />
                      <input
                        type="password"
                        value={apiKey}
                        onChange={(e) => setApiKey(e.target.value)}
                        placeholder="API Key (留空将自动降级本地引擎)"
                        className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                      />
                      <input
                        value={apiModel}
                        onChange={(e) => setApiModel(e.target.value)}
                        placeholder="模型名称 (e.g. deepseek-chat / gpt-4o-mini)"
                        className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                      />
                    </div>
                  )}
                </div>
              </div>
            </aside>

            {/* Right Results & Graph Area */}
            <section className="space-y-4 lg:col-span-8">
              {/* Answer & Hallucination Audit Card */}
              {result && (
                <div
                  className={`rounded-xl border p-5 ${
                    result.hallucination_audit.abstained
                      ? "border-rose-500/40 bg-rose-950/20"
                      : result.hallucination_audit.risk_level === "MEDIUM"
                      ? "border-amber-500/40 bg-amber-950/15"
                      : "border-emerald-500/35 bg-emerald-950/15"
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="flex items-center gap-2.5">
                      {result.hallucination_audit.abstained ? (
                        <ShieldAlert className="h-6 w-6 text-rose-400" />
                      ) : (
                        <ShieldCheck className="h-6 w-6 text-emerald-400" />
                      )}
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-bold text-white">
                            {result.hallucination_audit.abstained
                              ? "幻觉风险拦截 · 已安全拒答"
                              : "多跳推理完成 · 证据链忠实校验通过"}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                              result.hallucination_audit.risk_level === "HIGH"
                                ? "bg-rose-500/20 text-rose-300"
                                : result.hallucination_audit.risk_level === "MEDIUM"
                                ? "bg-amber-500/20 text-amber-300"
                                : "bg-emerald-500/20 text-emerald-300"
                            }`}
                          >
                            风险等级: {result.hallucination_audit.risk_level}
                          </span>
                        </div>
                        <div className="mt-0.5 text-xs text-slate-400">
                          实体链接：
                          {result.linked_entities.length > 0
                            ? result.linked_entities
                                .map((e) => `${e.entity} (${(e.score * 100).toFixed(0)}%)`)
                                .join(" · ")
                            : "未匹配到图谱实体"}
                        </div>
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-2 text-xs">
                      <span className="rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-slate-300">
                        证据置信度:{" "}
                        <b className="text-sky-300">
                          {(result.hallucination_audit.evidence_confidence * 100).toFixed(1)}%
                        </b>
                      </span>
                      <span className="rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-slate-300">
                        对比间隔 Δ:{" "}
                        <b className="text-violet-300">
                          {result.hallucination_audit.contrastive_margin.toFixed(3)}
                        </b>
                      </span>
                      <span className="rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-slate-300">
                        扩展节点: <b>{result.search_stats.expanded_nodes}</b> ·{" "}
                        <b>{result.search_stats.total_latency_ms} ms</b>
                      </span>
                    </div>
                  </div>

                  <div className="mt-3 whitespace-pre-line rounded-lg bg-slate-950/70 p-3.5 text-sm leading-relaxed text-slate-100">
                    {result.answer_text}
                  </div>

                  <div className="mt-2.5 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                    {result.hallucination_audit.audit_notes.map((n, i) => (
                      <span key={i} className="flex items-center gap-1">
                        <Activity className="h-3 w-3 text-sky-400" />
                        {n}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* Interactive Knowledge Graph */}
              <KnowledgeGraphChart
                subgraph={activeGraph}
                height={430}
                highlightEntities={highlightEntities}
              />

              {/* Ranked Reasoning Paths */}
              {result && result.paths.length > 0 && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                  <h3 className="mb-3 text-sm font-semibold text-slate-200">
                    Top-{result.paths.length} 检索与对比重排多跳证据路径
                  </h3>
                  <div className="space-y-2">
                    {result.paths.slice(0, 6).map((p, idx) => (
                      <div
                        key={idx}
                        className={`rounded-lg border p-3 text-xs ${
                          idx === 0
                            ? "border-amber-500/40 bg-amber-500/10"
                            : "border-slate-800 bg-slate-950/60"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-amber-300">
                              #{idx + 1} · {p.hop_count}-Hop
                            </span>
                            <span className="rounded bg-blue-500/15 px-1.5 py-0.5 text-[10px] text-sky-300">
                              {p.source_method}
                            </span>
                            <span className="font-semibold text-white">目标实体：{p.end_entity}</span>
                          </div>
                          <div className="flex items-center gap-3 font-mono text-[11px] text-slate-400">
                            <span>语义={p.semantic_score.toFixed(3)}</span>
                            <span>对比={p.contrastive_score.toFixed(3)}</span>
                            <span className="font-bold text-emerald-300">
                              综合={p.final_score.toFixed(3)}
                            </span>
                          </div>
                        </div>
                        <div className="mt-1.5 font-mono text-[11px] text-slate-300">
                          {p.text}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>
        )}

        {/* ================= TAB 2: LIVE SIDE-BY-SIDE COMPARE ================= */}
        {tab === "compare" && (
          <div className="space-y-5">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
                <div className="md:col-span-3">
                  <label className="mb-1 block text-xs text-slate-400">数据集</label>
                  <select
                    value={datasetKey}
                    onChange={(e) => setDatasetKey(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                  >
                    {datasets.map((d) => (
                      <option key={d.key} value={d.key}>
                        {d.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="md:col-span-3">
                  <label className="mb-1 block text-xs text-slate-400">对比基线方法</label>
                  <select
                    value={baselineMode}
                    onChange={(e) => setBaselineMode(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                  >
                    <option value="dense_rag">Dense-RAG (纯向量检索 · 无幻觉门控)</option>
                    <option value="bfs">BFS (无启发广度优先 · 无幻觉门控)</option>
                    <option value="astar">A* Only (无校准 · 无对比重排 · 无门控)</option>
                  </select>
                </div>
                <div className="md:col-span-4">
                  <label className="mb-1 block text-xs text-slate-400">测试问题</label>
                  <input
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                  />
                </div>
                <div className="flex items-end md:col-span-2">
                  <button
                    disabled={comparing}
                    onClick={() => handleRunCompare()}
                    className="w-full rounded-lg bg-blue-600 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-60"
                  >
                    {comparing ? "对比运行中..." : "开始实时对比"}
                  </button>
                </div>
              </div>

              {currentDataset && (
                <div className="mt-3 flex flex-wrap gap-2">
                  {currentDataset.presets.slice(0, 8).map((p) => (
                    <button
                      key={p.id}
                      onClick={() => {
                        setQuestion(p.question);
                        handleRunCompare(p.question);
                      }}
                      className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-[11px] text-slate-300 hover:border-blue-500"
                    >
                      [{!p.answerable ? "幻觉陷阱" : `${p.hops}跳`}] {p.question.slice(0, 26)}...
                    </button>
                  ))}
                </div>
              )}
            </div>

            {compareRes && (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                {[
                  { title: `基线方案 (${compareRes.baseline.search_stats.mode})`, data: compareRes.baseline, isFull: false },
                  { title: "HybridKG-Reasoner (完整五模块框架)", data: compareRes.hybrid_full, isFull: true },
                ].map((side) => (
                  <div
                    key={side.title}
                    className={`rounded-xl border p-5 space-y-3 ${
                      side.isFull
                        ? "border-blue-500/50 bg-blue-950/15"
                        : "border-slate-800 bg-slate-900/70"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <h3 className="text-sm font-bold text-white">{side.title}</h3>
                      <span
                        className={`flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                          side.data.hallucination_audit.abstained
                            ? "bg-emerald-500/20 text-emerald-300"
                            : side.data.hallucination_audit.risk_level === "HIGH"
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-sky-500/20 text-sky-300"
                        }`}
                      >
                        {side.data.hallucination_audit.abstained ? (
                          <ShieldAlert className="h-3.5 w-3.5" />
                        ) : (
                          <CheckCircle2 className="h-3.5 w-3.5" />
                        )}
                        置信度 {(side.data.hallucination_audit.evidence_confidence * 100).toFixed(1)}%
                      </span>
                    </div>

                    <div className="whitespace-pre-line rounded-lg bg-slate-950/80 p-3.5 text-xs leading-relaxed text-slate-200">
                      {side.data.answer_text}
                    </div>

                    <div className="space-y-1.5">
                      <div className="text-[11px] font-semibold text-slate-400">Top-3 候选推理路径：</div>
                      {side.data.paths.slice(0, 3).map((p, i) => (
                        <div key={i} className="rounded bg-slate-950/60 px-2.5 py-1.5 font-mono text-[11px] text-slate-300">
                          #{i + 1} [{p.hop_count}-Hop | {p.final_score.toFixed(3)}] {p.text}
                        </div>
                      ))}
                      {side.data.paths.length === 0 && (
                        <div className="text-xs text-slate-500">未检索到连通路径</div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {compareRes?.hybrid_full.subgraph && (
              <KnowledgeGraphChart
                subgraph={compareRes.hybrid_full.subgraph}
                height={380}
                highlightEntities={compareRes.hybrid_full.answer_entities.slice(0, 2)}
              />
            )}
          </div>
        )}

        {/* ================= TAB 3: EXPERIMENTS DASHBOARD ================= */}
        {tab === "experiments" && (
          <ExperimentsDashboard bundle={experiments} loading={expLoading} />
        )}
      </main>
    </div>
  );
}
