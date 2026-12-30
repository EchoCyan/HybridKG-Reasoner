import { useEffect, useRef, useState } from "react";
import * as echarts from "echarts";
import type { DatasetExperimentResult, ExperimentBundle } from "../types";

interface Props {
  bundle: ExperimentBundle | null;
  loading: boolean;
}

function EChartBox({ option, height = 320 }: { option: echarts.EChartsOption; height?: number }) {
  const ref = useRef<HTMLDivElement | null>(null);
  const inst = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current);
    inst.current = chart;
    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.dispose();
    };
  }, []);

  useEffect(() => {
    inst.current?.setOption(option, true);
  }, [option]);

  return <div ref={ref} style={{ height }} className="w-full" />;
}

export function ExperimentsDashboard({ bundle, loading }: Props) {
  const [selectedDs, setSelectedDs] = useState<"ai_scikg_zh" | "webqsp_freebase">("ai_scikg_zh");
  const [pcaView, setPcaView] = useState<"after" | "before">("after");

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-10 text-center text-slate-400">
        正在加载实验评估数据...
      </div>
    );
  }
  if (!bundle) {
    return (
      <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-8 text-center text-amber-200">
        尚未检测到实验结果文件（data/experiments/results.json），请先运行{" "}
        <code>backend/scripts/run_experiments.py</code>。
      </div>
    );
  }

  const data: DatasetExperimentResult = bundle[selectedDs];
  const fullRow = data.ablation_results.find((r) => r.key === "full_system") ?? data.ablation_results[data.ablation_results.length - 1];
  const denseRow = data.ablation_results.find((r) => r.key === "dense_rag");

  const mainBarOption: echarts.EChartsOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    legend: { top: 4, textStyle: { color: "#cbd5e1", fontSize: 11 } },
    grid: { left: 48, right: 20, top: 42, bottom: 72 },
    xAxis: {
      type: "category",
      data: data.ablation_results.map((r) => r.label.replace(/（.*?）|\(.*?\)/g, "").trim()),
      axisLabel: { color: "#94a3b8", rotate: 22, fontSize: 10 },
      axisLine: { lineStyle: { color: "#334155" } },
    },
    yAxis: {
      type: "value",
      max: 100,
      axisLabel: { color: "#94a3b8", formatter: "{value}%" },
      splitLine: { lineStyle: { color: "rgba(51,65,85,0.4)", type: "dashed" } },
    },
    series: [
      {
        name: "Hits@1",
        type: "bar",
        itemStyle: { color: "#38bdf8", borderRadius: [4, 4, 0, 0] },
        data: data.ablation_results.map((r) => +(r.hits1 * 100).toFixed(2)),
      },
      {
        name: "MRR",
        type: "bar",
        itemStyle: { color: "#34d399", borderRadius: [4, 4, 0, 0] },
        data: data.ablation_results.map((r) => +(r.mrr * 100).toFixed(2)),
      },
      {
        name: "Safe-F1",
        type: "bar",
        itemStyle: { color: "#fbbf24", borderRadius: [4, 4, 0, 0] },
        data: data.ablation_results.map((r) => +(r.safe_f1 * 100).toFixed(2)),
      },
      {
        name: "幻觉率 HR↓",
        type: "line",
        smooth: true,
        symbolSize: 7,
        itemStyle: { color: "#fb7185" },
        lineStyle: { width: 2.5, color: "#fb7185" },
        data: data.ablation_results.map((r) => +(r.hallucination_rate * 100).toFixed(2)),
      },
    ],
  };

  const gaOption: echarts.EChartsOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: { top: 4, textStyle: { color: "#cbd5e1", fontSize: 11 } },
    grid: { left: 48, right: 20, top: 38, bottom: 38 },
    xAxis: {
      type: "category",
      name: "Gen",
      data: data.ga_history.map((g) => `G${g.generation}`),
      axisLabel: { color: "#94a3b8" },
    },
    yAxis: {
      type: "value",
      scale: true,
      axisLabel: { color: "#94a3b8" },
      splitLine: { lineStyle: { color: "rgba(51,65,85,0.4)", type: "dashed" } },
    },
    series: [
      {
        name: "历史最优适应度 Best",
        type: "line",
        smooth: true,
        itemStyle: { color: "#38bdf8" },
        lineStyle: { width: 2.6 },
        data: data.ga_history.map((g) => g.best_fitness),
      },
      {
        name: "种群平均适应度 Mean",
        type: "line",
        smooth: true,
        itemStyle: { color: "#34d399" },
        lineStyle: { width: 2, type: "dashed" },
        data: data.ga_history.map((g) => g.mean_fitness),
      },
    ],
  };

  const thresholdOption: echarts.EChartsOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: { top: 4, textStyle: { color: "#cbd5e1", fontSize: 11 } },
    grid: { left: 48, right: 20, top: 38, bottom: 38 },
    xAxis: {
      type: "category",
      data: data.threshold_sweep.map((t) => t.theta_abstain.toFixed(2)),
      axisLabel: { color: "#94a3b8" },
    },
    yAxis: {
      type: "value",
      max: 100,
      axisLabel: { color: "#94a3b8", formatter: "{value}%" },
      splitLine: { lineStyle: { color: "rgba(51,65,85,0.4)", type: "dashed" } },
    },
    series: [
      {
        name: "Hits@1 ↑",
        type: "line",
        smooth: true,
        itemStyle: { color: "#38bdf8" },
        data: data.threshold_sweep.map((t) => +(t.hits1 * 100).toFixed(1)),
      },
      {
        name: "幻觉率 HR ↓",
        type: "line",
        smooth: true,
        itemStyle: { color: "#fb7185" },
        data: data.threshold_sweep.map((t) => +(t.hallucination_rate * 100).toFixed(1)),
      },
      {
        name: "安全忠实度 Safe-F1 ↑",
        type: "line",
        smooth: true,
        itemStyle: { color: "#34d399" },
        lineStyle: { width: 2.8 },
        data: data.threshold_sweep.map((t) => +(t.safe_f1 * 100).toFixed(1)),
      },
    ],
  };

  const pts = data.calibration_diagnostics.points || [];
  const hdPts = pts.filter((p) => !p.is_long_tail);
  const ltPts = pts.filter((p) => p.is_long_tail);

  const pcaOption: echarts.EChartsOption = {
    backgroundColor: "transparent",
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as { data: [number, number, string, number, number] };
        return `<b>${p.data[2]}</b><br/>度数 deg=${p.data[3]}<br/>校准偏移量=${p.data[4]}`;
      },
    },
    legend: { top: 4, textStyle: { color: "#cbd5e1", fontSize: 11 } },
    grid: { left: 42, right: 20, top: 38, bottom: 32 },
    xAxis: { type: "value", scale: true, axisLabel: { color: "#94a3b8" }, splitLine: { lineStyle: { color: "rgba(51,65,85,0.3)" } } },
    yAxis: { type: "value", scale: true, axisLabel: { color: "#94a3b8" }, splitLine: { lineStyle: { color: "rgba(51,65,85,0.3)" } } },
    series: [
      {
        name: "高频基类实体 (deg > 3)",
        type: "scatter",
        symbolSize: 8,
        itemStyle: { color: "#38bdf8", opacity: 0.8 },
        data: hdPts.map((p) => [
          pcaView === "after" ? p.cal_x : p.raw_x,
          pcaView === "after" ? p.cal_y : p.raw_y,
          p.entity,
          p.degree,
          p.shift,
        ]),
      },
      {
        name: "长尾小样本实体 (deg ≤ 3)",
        type: "scatter",
        symbol: "diamond",
        symbolSize: 10,
        itemStyle: { color: pcaView === "after" ? "#34d399" : "#fb7185", opacity: 0.9 },
        data: ltPts.map((p) => [
          pcaView === "after" ? p.cal_x : p.raw_x,
          pcaView === "after" ? p.cal_y : p.raw_y,
          p.entity,
          p.degree,
          p.shift,
        ]),
      },
    ],
  };

  return (
    <div className="space-y-6">
      {/* Top Dataset Selector & KPI Strip */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div>
          <h2 className="text-lg font-semibold text-white">基准测试与消融实验看板</h2>
          <p className="text-xs text-slate-400">
            运行设备：{bundle.device.toUpperCase()} · 向量模型：{bundle.embedding_model} · 实验生成时间：{bundle.generated_at}
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => setSelectedDs("ai_scikg_zh")}
            className={`rounded-lg px-3.5 py-2 text-xs font-medium transition ${
              selectedDs === "ai_scikg_zh"
                ? "bg-blue-600 text-white shadow-lg shadow-blue-600/20"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            AI-SciKG-ZH (中文多跳基准)
          </button>
          <button
            onClick={() => setSelectedDs("webqsp_freebase")}
            className={`rounded-lg px-3.5 py-2 text-xs font-medium transition ${
              selectedDs === "webqsp_freebase"
                ? "bg-blue-600 text-white shadow-lg shadow-blue-600/20"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            WebQSP-Freebase (公开基准)
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">完整框架 Hits@1</div>
          <div className="mt-1 text-2xl font-bold text-sky-400">
            {(fullRow.hits1 * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-emerald-400">
            较 Dense-RAG +{(((fullRow.hits1 - (denseRow?.hits1 ?? 0)) * 100)).toFixed(1)} pt
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">长尾实体 Hits@1 (deg≤3)</div>
          <div className="mt-1 text-2xl font-bold text-emerald-400">
            {(fullRow.long_tail_hits1 * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-400">
            各向异性下降 {data.calibration_diagnostics.isotropy_gain.toFixed(3)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">不可回答陷阱幻觉率 HR↓</div>
          <div className="mt-1 text-2xl font-bold text-rose-400">
            {(fullRow.hallucination_rate * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-emerald-400">
            安全拒答准确率 {(fullRow.abstention_acc * 100).toFixed(1)}%
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">安全忠实度 Safe-F1</div>
          <div className="mt-1 text-2xl font-bold text-amber-400">
            {(fullRow.safe_f1 * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-400">
            平均推理耗时 {fullRow.avg_latency_ms.toFixed(1)} ms
          </div>
        </div>
      </div>

      {/* Main Ablation Chart */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <h3 className="mb-2 text-sm font-semibold text-slate-200">
          全量基线与消融实验对比（{data.dataset} 独立测试集）
        </h3>
        <EChartBox option={mainBarOption} height={340} />
      </div>

      {/* GA + Threshold Sweep */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-200">遗传算法（GA）多目标进化收敛曲线</h3>
          <p className="mb-2 text-xs text-slate-400">
            最优基因参数：w_hop={data.ga_best_params.w_hop} · w_rel={data.ga_best_params.w_rel} · c_puct={data.ga_best_params.c_puct} · θ_abstain={data.ga_best_params.theta_abstain}
          </p>
          <EChartBox option={gaOption} height={280} />
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-200">幻觉拒答阈值 θ_abstain 灵敏度权衡曲线</h3>
          <p className="mb-2 text-xs text-slate-400">
            平衡可回答查询 Hits@1 与不可回答查询幻觉率 HR，验证 GA 自动寻优阈值的有效性
          </p>
          <EChartBox option={thresholdOption} height={280} />
        </div>
      </div>

      {/* Calibration PCA + Detailed Table */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-200">小样本特征校准空间（PCA 2D）</h3>
              <p className="text-xs text-slate-400">
                校准前各向异性 {data.calibration_diagnostics.raw_anisotropy} → 校准后{" "}
                <span className="text-emerald-400">{data.calibration_diagnostics.calibrated_anisotropy}</span>
              </p>
            </div>
            <div className="flex gap-1.5">
              <button
                onClick={() => setPcaView("before")}
                className={`rounded px-2.5 py-1 text-xs ${
                  pcaView === "before" ? "bg-rose-500/80 text-white" : "bg-slate-800 text-slate-300"
                }`}
              >
                校准前
              </button>
              <button
                onClick={() => setPcaView("after")}
                className={`rounded px-2.5 py-1 text-xs ${
                  pcaView === "after" ? "bg-emerald-600 text-white" : "bg-slate-800 text-slate-300"
                }`}
              >
                校准后
              </button>
            </div>
          </div>
          <EChartBox option={pcaOption} height={280} />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">详细消融实验指标表</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-2">方法</th>
                  <th className="py-2 px-1.5 text-right">Hits@1</th>
                  <th className="py-2 px-1.5 text-right">Hits@3</th>
                  <th className="py-2 px-1.5 text-right">MRR</th>
                  <th className="py-2 px-1.5 text-right">长尾H@1</th>
                  <th className="py-2 px-1.5 text-right">幻觉率↓</th>
                  <th className="py-2 pl-1.5 text-right">Safe-F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.ablation_results.map((r) => {
                  const isFull = r.key === "full_system";
                  return (
                    <tr key={r.key} className={isFull ? "bg-blue-500/10 font-semibold text-sky-300" : "text-slate-300"}>
                      <td className="py-2 pr-2">{r.label}</td>
                      <td className="py-2 px-1.5 text-right">{(r.hits1 * 100).toFixed(1)}%</td>
                      <td className="py-2 px-1.5 text-right">{(r.hits3 * 100).toFixed(1)}%</td>
                      <td className="py-2 px-1.5 text-right">{(r.mrr * 100).toFixed(1)}%</td>
                      <td className="py-2 px-1.5 text-right">{(r.long_tail_hits1 * 100).toFixed(1)}%</td>
                      <td className="py-2 px-1.5 text-right text-rose-400">{(r.hallucination_rate * 100).toFixed(1)}%</td>
                      <td className="py-2 pl-1.5 text-right text-emerald-400">{(r.safe_f1 * 100).toFixed(1)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
