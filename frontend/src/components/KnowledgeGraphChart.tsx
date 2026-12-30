import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { SubgraphPayload } from "../types";

interface Props {
  subgraph: SubgraphPayload | null;
  height?: number;
  highlightEntities?: string[];
}

const PALETTE = [
  "#38bdf8",
  "#a78bfa",
  "#34d399",
  "#fbbf24",
  "#fb7185",
  "#60a5fa",
  "#f472b6",
  "#2dd4bf",
];

export function KnowledgeGraphChart({
  subgraph,
  height = 430,
  highlightEntities = [],
}: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = echarts.init(containerRef.current, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.dispose();
    };
  }, []);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !subgraph) return;

    const hlEntitySet = new Set(highlightEntities);
    const hlNodeFromEdge = new Set<string>();
    for (const e of subgraph.edges) {
      if (e.highlighted) {
        hlNodeFromEdge.add(e.source);
        hlNodeFromEdge.add(e.target);
      }
    }

    const categories = subgraph.categories.map((name, i) => ({
      name,
      itemStyle: { color: PALETTE[i % PALETTE.length] },
    }));
    const catMap = new Map(subgraph.categories.map((c, i) => [c, i]));

    const nodes = subgraph.nodes.map((n) => {
      const isHighlighted = hlEntitySet.has(n.id) || hlNodeFromEdge.has(n.id);
      return {
        id: n.id,
        name: n.name,
        category: catMap.get(n.category) ?? 0,
        symbol: n.is_long_tail ? "diamond" : "circle",
        symbolSize: isHighlighted ? Math.max(n.symbolSize + 8, 28) : n.symbolSize,
        value: n.degree,
        itemStyle: isHighlighted
          ? {
              borderColor: "#facc15",
              borderWidth: 3,
              shadowBlur: 14,
              shadowColor: "rgba(250, 204, 21, 0.7)",
            }
          : {
              borderColor: n.is_long_tail ? "#38bdf8" : "rgba(15,23,42,0.8)",
              borderWidth: n.is_long_tail ? 1.8 : 1,
            },
        label: {
          show: isHighlighted || subgraph.nodes.length <= 48,
          color: isHighlighted ? "#fef08a" : "#e2e8f0",
          fontSize: isHighlighted ? 12 : 10,
          fontWeight: isHighlighted ? "bold" : "normal",
        },
        extra: n,
      };
    });

    const links = subgraph.edges.map((e) => ({
      source: e.source,
      target: e.target,
      value: e.relation,
      lineStyle: e.highlighted
        ? {
            color: "#fbbf24",
            width: 3.4,
            opacity: 1,
            curveness: 0.14,
          }
        : {
            color: "rgba(148, 163, 184, 0.32)",
            width: 1.2,
            opacity: 0.6,
            curveness: 0.1,
          },
      label: {
        show: e.highlighted,
        formatter: e.relation,
        color: "#fde68a",
        fontSize: 10,
        backgroundColor: "rgba(15, 23, 42, 0.8)",
        padding: [2, 5],
        borderRadius: 4,
      },
      emphasis: {
        lineStyle: { width: 3.5, color: "#38bdf8" },
      },
    }));

    chart.setOption(
      {
        backgroundColor: "transparent",
        tooltip: {
          trigger: "item",
          backgroundColor: "rgba(15, 23, 42, 0.95)",
          borderColor: "rgba(56, 189, 248, 0.4)",
          textStyle: { color: "#f1f5f9", fontSize: 12 },
          formatter: (params: unknown) => {
            const p = params as {
              dataType: string;
              data: {
                name?: string;
                source?: string;
                target?: string;
                value?: string | number;
                extra?: {
                  category: string;
                  degree: number;
                  is_long_tail: boolean;
                  description?: string;
                };
              };
            };
            if (p.dataType === "edge") {
              return `<div style="font-weight:600;color:#fde68a">${p.data.source} → ${p.data.target}</div>
                      <div style="margin-top:4px">关系：<code>${p.data.value}</code></div>`;
            }
            const ex = p.data.extra;
            if (!ex) return p.data.name ?? "";
            const badge = ex.is_long_tail
              ? `<span style="color:#38bdf8">[长尾小样本 · deg=${ex.degree}]</span>`
              : `<span style="color:#94a3b8">[高频节点 · deg=${ex.degree}]</span>`;
            return `<div style="max-width:260px;white-space:normal">
              <div style="font-weight:700;font-size:13px;color:#fff">${p.data.name}</div>
              <div style="margin-top:3px;font-size:11px">类别：${ex.category} ${badge}</div>
              ${ex.description ? `<div style="margin-top:5px;color:#cbd5e1;font-size:11px">${ex.description}</div>` : ""}
            </div>`;
          },
        },
        legend: {
          type: "scroll",
          bottom: 4,
          textStyle: { color: "#94a3b8", fontSize: 11 },
          pageTextStyle: { color: "#94a3b8" },
          data: categories.map((c) => c.name),
        },
        series: [
          {
            type: "graph",
            layout: "force",
            roam: true,
            draggable: true,
            edgeSymbol: ["none", "arrow"],
            edgeSymbolSize: [4, 8],
            categories,
            data: nodes,
            links,
            force: {
              repulsion: 260,
              edgeLength: [75, 145],
              gravity: 0.08,
            },
            label: {
              position: "right",
            },
            emphasis: {
              focus: "adjacency",
            },
          },
        ],
      },
      true
    );
  }, [subgraph, highlightEntities]);

  return (
    <div className="relative w-full rounded-xl border border-slate-800 bg-slate-900/70">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2 text-xs text-slate-400">
        <span>知识图谱交互式力导向视图（滚轮缩放 / 拖拽节点 / 悬停查看详情）</span>
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-400" />
            高亮推理路径
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 rotate-45 border border-sky-400 bg-sky-400/30" />
            长尾实体 (deg≤3)
          </span>
        </div>
      </div>
      <div ref={containerRef} style={{ height }} className="w-full" />
    </div>
  );
}
