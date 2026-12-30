# HybridKG-Reasoner

> **融合启发式搜索（A\* / MCTS）、遗传算法优化（GA）、小样本特征校准、对比式检索增强（Contrastive RAG）与大模型语义引导的知识图谱多跳推理与幻觉抑制系统**

本项目为 2026 秋学期《人工智能》期末课程论文配套开源系统与完整实验复现代码仓库，围绕知识图谱多跳问答（1/2/3-Hop）与大模型幻觉拦截构建了“**问题—方法—验证—可视化演示**”全链路闭环。

---

## 核心特性

1. **小样本特征分布校准 (`backend/app/core/calibration.py`)**
   * 有符号幂变换（Tukey-like）消除嵌入空间各向异性；
   * 基于高频基类实体的关系原型与 Ledoit-Wolf 自适应收缩协方差正则化（杜绝奇异矩阵）；
   * 度自适应 Sigmoid 收缩融合，精准校准度数 $\le 3$ 的长尾小样本实体。
2. **A\* + MCTS 混合启发式路径搜索 (`backend/app/core/search.py`)**
   * 跳数感知残差查询向量（Residual Query）引导多跳关系推进；
   * A\* 快速剪枝并识别高分支熵前沿节点，再由 PUCT 先验引导 MCTS 探索深层多跳路径；
   * 内置 `BFS`、`Dense-RAG`、`A*`、`MCTS`、`Hybrid (A*+MCTS)` 五种搜索模式一键消融。
3. **遗传算法（GA）多目标超参数进化优化 (`backend/app/core/genetic_optimizer.py`)**
   * 编码 8 维连续染色体 $[w_{\text{hop}}, w_{\text{rel}}, w_{\text{heur}}, c_{\text{puct}}, \alpha_{\max}, \gamma_{\text{contrast}}, \beta_{\text{path}}, \theta_{\text{abstain}}]$；
   * 精英保留 + 锦标赛选择 + BLX-$\alpha$ 交叉 + 自适应退火变异，在无泄露验证集上自动求解准确率、安全忠实度与延迟的帕累托最优解。
4. **低方差对比式检索增强重排 (`backend/app/core/contrastive_rag.py`)**
   * 14 维路径文本语义对齐、图结构与查询概念覆盖特征；
   * 联合 InfoNCE 列表对比损失、硬负样本 Margin 损失与不可回答陷阱校准 BCE 损失进行 PyTorch GPU 训练。
5. **多后端大模型引导与幻觉抑制门控 (`backend/app/core/llm_reasoner.py`)**
   * 同时支持 **神经符号证据锚定引擎（离线零成本）**、**本地 GPU 开源大模型（Qwen2.5-1.5B-Instruct）** 与 **OpenAI 兼容 API（DeepSeek / 通义千问 / OpenAI）**；
   * 基于综合证据置信度与对比间隔触发高风险幻觉主动拦截与安全拒答。
6. **全栈交互式可视化系统 (`backend/app/main.py` + `frontend/`)**
   * 后端：FastAPI + Uvicorn；
   * 前端：最新版 React 19 + TypeScript + Vite 8 + Tailwind CSS 4 + ECharts 6；
   * 支持多跳路径动态金色高亮、长尾实体菱形标注、基线 vs 完整框架实时双栏对照、GA 进化收敛与 PCA 校准空间看板。

---

## 目录结构

```text
kg-hybrid-reasoning/
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   ├── graph.py               # 多关系知识图谱存储、度统计与局部子图提取
│   │   │   ├── encoder.py             # 多语言 GPU 向量编码、磁盘缓存与混合实体链接
│   │   │   ├── calibration.py         # 小样本特征分布校准与 PCA 诊断
│   │   │   ├── search.py              # BFS / Dense-RAG / A* / MCTS / Hybrid 搜索引擎
│   │   │   ├── contrastive_rag.py     # 低方差 PyTorch 对比式路径重排器
│   │   │   ├── genetic_optimizer.py   # 8 维连续染色体遗传算法优化器
│   │   │   ├── llm_reasoner.py        # 三后端 LLM 推理与证据链幻觉抑制门控
│   │   │   └── pipeline.py            # 统一五模块编排与全消融控制管道
│   │   ├── data/
│   │   │   └── build_datasets.py      # AI-SciKG-ZH 与官方 RoG-WebQSP 基准构建器
│   │   └── main.py                    # FastAPI REST API 服务
│   ├── scripts/
│   │   └── run_experiments.py         # 完整训练、GA 寻优、双基准消融评测与 300-DPI 绘图
│   └── tests/
│       └── test_api_smoke.py          # 端到端 API 冒烟测试
├── frontend/                          # React 19 + Vite 8 + Tailwind 4 + ECharts 6 前端
├── data/
│   ├── ai_scikg_zh/                   # 中文人工智能多跳知识图谱与评测基准
│   ├── webqsp_freebase/               # 官方 HuggingFace rmanluo/RoG-webqsp 清洗基准
│   ├── artifacts/                     # 已训练对比重排器权重与 GA 最优参数
│   └── experiments/results.json       # 双基准全量对比与消融实验原始结果
├── paper/
│   ├── paper.md                       # 课程论文 Markdown 源码
│   └── figures/                       # 5 张 300-DPI 论文实验图
├── pyproject.toml                     # Python uv 项目配置
├── .env.example                       # 可选 LLM API / 本地模型配置示例
└── start_demo.sh                      # 前后端一键启动脚本
```

---

## 快速开始

### 1. 安装依赖

```bash
# 安装 Python 依赖（推荐使用 uv）
uv sync

# 安装前端依赖
cd frontend && npm install && cd ..
```

### 2. 运行基准实验与图表生成（可选，仓库已附带实验产物）

```bash
.venv/bin/python backend/scripts/run_experiments.py
```

### 3. 一键启动前后端演示系统

```bash
./start_demo.sh
```

启动后访问：
* **前端可视化系统**：`http://localhost:5173`
* **FastAPI 接口文档**：`http://127.0.0.1:8000/docs`

### 4. 配置可选外部大模型 API 或本地 GPU 大模型

复制 `.env.example` 为 `.env`，按需配置外部兼容 OpenAI 的 API（或在前端左侧“大模型语义引导与生成后端”面板中直接填写）：

```env
LLM_API_BASE=https://api.deepseek.com/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=deepseek-chat
LOCAL_LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
```

---

## 核心实验结果摘要

| 数据集 | 方法 | Hits@1 | Hits@3 | MRR | 幻觉率 HR↓ | Safe-F1↑ | 平均延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AI-SciKG-ZH** | Dense-RAG (基线) | 31.9% | 49.3% | 41.2% | 100.0% | 0.0% | 0.1 ms |
| **AI-SciKG-ZH** | Hybrid + 小样本校准 | **55.1%** | 63.8% | 60.2% | 100.0% | 0.0% | 12.6 ms |
| **AI-SciKG-ZH** | HybridKG (GA调优·无门控) | 52.2% | **75.4%** | **64.5%** | 100.0% | 0.0% | 22.4 ms |
| **AI-SciKG-ZH** | **HybridKG-Reasoner (完整)** | 47.8% | 66.7% | 58.3% | **21.7%** | **59.4%** | **14.9 ms** |
| **WebQSP-Freebase** | BFS (基线) | 17.6% | 23.2% | 20.5% | 100.0% | 0.0% | 15.4 ms |
| **WebQSP-Freebase** | Dense-RAG (基线) | 25.0% | 37.0% | 31.6% | 100.0% | 0.0% | 3.0 ms |
| **WebQSP-Freebase** | Hybrid + 校准 + 对比RAG | 26.9% | **45.4%** | **36.4%** | 100.0% | 0.0% | 29.1 ms |
| **WebQSP-Freebase** | **HybridKG-Reasoner (完整)** | 22.2% | 39.8% | 30.7% | **0.0%** | **36.4%** | **13.1 ms** |
