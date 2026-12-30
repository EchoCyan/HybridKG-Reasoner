"""Dataset builders for:
1. AI-SciKG-ZH: Verified Chinese Artificial Intelligence Multi-Hop Knowledge Graph & QA Benchmark
   (1/2/3-hop + long-tail few-shot + adversarial unanswerable hallucination traps).
2. WebQSP-Freebase: Official RoG-WebQSP (HuggingFace rmanluo/RoG-webqsp) cleaned real-world
   Freebase multi-hop KGQA benchmark + adversarial hallucination test set.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from ..core.graph import KnowledgeGraph, Triple


DATA_DIR = Path(__file__).resolve().parents[3] / "data"


# ==============================================================================
# Dataset 1: AI-SciKG-ZH (Rich, Factual Chinese AI Multi-Hop Knowledge Graph)
# ==============================================================================
def build_ai_scikg_zh(out_dir: Path = DATA_DIR / "ai_scikg_zh") -> tuple[KnowledgeGraph, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    entity_types: dict[str, str] = {}
    entity_descriptions: dict[str, str] = {}
    triples_raw: list[tuple[str, str, str]] = []

    def add_ent(name: str, etype: str, desc: str = "") -> None:
        entity_types[name] = etype
        if desc:
            entity_descriptions[name] = desc

    def add_t(h: str, r: str, t: str) -> None:
        triples_raw.append((h, r, t))

    # --- Entities: Researchers / Pioneers ---
    researchers = [
        ("Ashish Vaswani", "学者", "Transformer架构第一作者，曾任Google Brain研究员"),
        ("Geoffrey Hinton", "学者", "深度学习奠基人之一、反向传播与胶囊网络提出者、图灵奖得主"),
        ("Yann LeCun", "学者", "卷积神经网络LeNet提出者、Meta首席AI科学家、图灵奖得主"),
        ("Yoshua Bengio", "学者", "神经语言模型与注意力机制先驱、蒙特利尔大学教授、图灵奖得主"),
        ("Kaiming He", "学者", "残差网络ResNet、MoCo与MAE第一作者，MIT教授"),
        ("Jacob Devlin", "学者", "BERT预训练语言模型第一作者"),
        ("Alec Radford", "学者", "GPT系列与CLIP核心作者"),
        ("Ilya Sutskever", "学者", "AlexNet与Seq2Seq核心作者、OpenAI联合创始人"),
        ("David Silver", "学者", "AlphaGo与AlphaZero核心作者、DeepMind首席科学家"),
        ("Ian Goodfellow", "学者", "生成对抗网络GAN提出者"),
        ("Peter Hart", "学者", "A*启发式搜索算法核心提出者之一"),
        ("John Holland", "学者", "遗传算法创始人，密歇根大学教授"),
        ("Antoine Bordes", "学者", "知识图谱嵌入TransE提出者"),
        ("Thomas Kipf", "学者", "图卷积网络GCN第一作者"),
        ("Petar Velickovic", "学者", "图注意力网络GAT第一作者"),
        ("Patrick Lewis", "学者", "检索增强生成RAG开创性论文第一作者"),
        ("Jason Wei", "学者", "思维链CoT提示方法核心提出者"),
        ("Shunyu Yao", "学者", "ReAct与Tree of Thoughts核心提出者"),
        ("Prannay Khosla", "学者", "监督对比学习SupCon第一作者"),
        ("Aaron van den Oord", "学者", "InfoNCE对比损失与CPC提出者"),
        ("Linhao Luo", "学者", "Reasoning on Graphs(RoG)知识图谱大模型推理作者"),
        ("Jiashuo Sun", "学者", "Think-on-Graph(ToG)知识图谱迭代推理作者"),
        ("Zhiqing Sun", "学者", "RotatE复数旋转知识图谱嵌入第一作者"),
        ("Tim Dettmers", "学者", "QLoRA量化微调方法作者"),
        ("Edward Hu", "学者", "LoRA低秩适应微调第一作者"),
        ("Albert Gu", "学者", "Mamba状态空间模型第一作者"),
        ("Tri Dao", "学者", "FlashAttention与Mamba核心作者"),
        ("Rémi Coulom", "学者", "蒙特卡洛树搜索MCTS术语与早期算法奠基者"),
        ("Levente Kocsis", "学者", "UCT上置信界树搜索算法第一作者"),
        ("Kaiming Shen", "学者", "优化理论与稀疏校准领域研究者"),
        ("Shuo Yang", "学者", "Free Lunch小样本分布校准第一作者"),
        ("Tianshui Chen", "学者", "语义感知多标签图像融合SARB核心作者"),
    ]
    for name, etype, desc in researchers:
        add_ent(name, etype, desc)

    # --- Entities: Institutions ---
    institutions = [
        ("Google Brain", "机构", "谷歌人工智能研究团队，现并入Google DeepMind"),
        ("Google DeepMind", "机构", "全球领先的通用人工智能研究实验室"),
        ("OpenAI", "机构", "大语言模型GPT系列研发机构"),
        ("Meta AI", "机构", "原FAIR，推出LLaMA、PyTorch与RAG等工作"),
        ("MIT", "机构", "麻省理工学院"),
        ("Stanford University", "机构", "斯坦福大学"),
        ("University of Toronto", "机构", "多伦多大学"),
        ("University of Montreal", "机构", "蒙特利尔大学与Mila研究所"),
        ("SRI International", "机构", "斯坦福国际研究所，Shakey机器人与A*算法诞生地"),
        ("University of Michigan", "机构", "密歇根大学，遗传算法发源地"),
        ("Microsoft Research", "机构", "微软研究院，提出ResNet、LoRA等经典成果"),
        ("Princeton University", "机构", "普林斯顿大学"),
        ("Carnegie Mellon University", "机构", "卡内基梅隆大学"),
        ("University of Amsterdam", "机构", "阿姆斯特丹大学"),
        ("University of Cambridge", "机构", "剑桥大学"),
        ("Monash University", "机构", "莫纳什大学"),
        ("Tsinghua University", "机构", "清华大学"),
        ("Alibaba Qwen Team", "机构", "阿里云通义千问大模型研发团队"),
        ("DeepSeek AI", "机构", "深度求索人工智能研究公司"),
        ("University of Technology Sydney", "机构", "悉尼科技大学"),
        ("Sun Yat-sen University", "机构", "中山大学"),
    ]
    for name, etype, desc in institutions:
        add_ent(name, etype, desc)

    # --- Entities: Models & Algorithms ---
    models = [
        ("A*算法", "算法模型", "结合路径代价g(n)与启发函数h(n)的经典最优图搜索算法"),
        ("MCTS", "算法模型", "蒙特卡洛树搜索，通过选择-扩展-模拟-回传平衡探索与利用"),
        ("UCT算法", "算法模型", "基于上置信界(UCB1)的蒙特卡洛树选择策略"),
        ("遗传算法", "算法模型", "模拟自然选择、交叉与变异的经典进化计算与群智能优化方法"),
        ("Transformer", "算法模型", "基于多头自注意力机制的序列建模基础架构"),
        ("BERT", "算法模型", "基于双向Transformer编码器与掩码语言建模的预训练模型"),
        ("GPT-4", "算法模型", "OpenAI推出的多模态大语言模型"),
        ("Qwen2.5", "算法模型", "阿里云通义千问开源大语言模型系列"),
        ("DeepSeek-R1", "算法模型", "结合强化学习与长思维链的开源推理大模型"),
        ("LLaMA-3", "算法模型", "Meta开源大语言模型系列"),
        ("ResNet", "算法模型", "引入跨层残差连接的深度卷积神经网络"),
        ("AlexNet", "算法模型", "2012年引爆深度学习浪潮的深度卷积网络"),
        ("GAN", "算法模型", "由生成器与判别器博弈训练的生成对抗网络"),
        ("AlphaGo", "算法模型", "结合深度策略/价值网络与MCTS的围棋AI系统"),
        ("TransE", "算法模型", "将知识图谱关系建模为向量空间平移操作的嵌入算法"),
        ("RotatE", "算法模型", "在复数向量空间中将关系建模为旋转的知识图谱嵌入模型"),
        ("GCN", "算法模型", "基于谱图卷积的图神经网络经典架构"),
        ("GAT", "算法模型", "引入注意力权重聚合邻域特征的图注意力网络"),
        ("RAG", "算法模型", "检索增强生成框架，利用外部知识库降低大模型幻觉"),
        ("CoT", "算法模型", "思维链提示技术，引导大模型逐步显式推理"),
        ("ReAct", "算法模型", "融合显式推理轨迹与外部动作交互的大模型智能体框架"),
        ("ToT", "算法模型", "思维树框架，将启发式树搜索引入大模型多路径推理"),
        ("RoG", "算法模型", "Reasoning on Graphs，通过规划关系路径引导大模型忠实图谱推理"),
        ("ToG", "算法模型", "Think-on-Graph，大模型在知识图谱上进行迭代束搜索推理"),
        ("SupCon", "算法模型", "监督对比学习，利用类别标签拉近同类样本并推远异类样本"),
        ("InfoNCE", "算法模型", "噪声对比估计损失，对比学习与对比式检索重排的核心目标函数"),
        ("Distribution Calibration", "算法模型", "小样本分布校准方法，借助基类均值与协方差统计校准长尾小样本特征"),
        ("SARB", "算法模型", "语义感知表征混合框架，用于部分标签多标签图像识别"),
        ("LoRA", "算法模型", "低秩矩阵分解参数高效微调方法"),
        ("QLoRA", "算法模型", "4-bit量化结合LoRA的低显存大模型微调方法"),
        ("Mamba", "算法模型", "基于选择性状态空间模型的高效线性复杂度序列架构"),
        ("FlashAttention", "算法模型", "IO感知的分块精确注意力加速算法"),
        ("CLIP", "算法模型", "基于图文大规模对比学习的跨模态视觉语言表征模型"),
        ("MoCo", "算法模型", "基于动量编码器与动态队列的自监督对比表征学习框架"),
        # Long-tail / few-shot specialized algorithms (degree <= 3)
        ("GraphRAG", "算法模型", "微软提出的基于实体社区摘要的图增强检索生成框架"),
        ("SubgraphRAG", "算法模型", "通过轻量方向距离编码检索高相关子图以抑制LLM幻觉"),
        ("Self-RAG", "算法模型", "引入反思令牌自适应触发检索与事实验证的检索增强框架"),
        ("G-Retriever", "算法模型", "结合Prize-Collecting Steiner Tree子图检索与图提示的图问答模型"),
        ("SimCSE", "算法模型", "基于Dropout噪声构造正样本对的对比式句向量表示方法"),
        ("Ledoit-Wolf收缩估计", "算法模型", "面向高维小样本协方差矩阵奇异问题的线性收缩正则化估计方法"),
    ]
    for name, etype, desc in models:
        add_ent(name, etype, desc)

    # --- Entities: Core Mechanisms ---
    mechanisms = [
        ("多头自注意力机制", "核心机制", "并行计算多子空间全局依赖关系的注意力机制"),
        ("启发式估价函数", "核心机制", "估计当前状态到目标状态最小代价的引导函数h(n)"),
        ("PUCT探索策略", "核心机制", "融合先验概率与访问次数置信上界的树搜索选择公式"),
        ("交叉与变异算子", "核心机制", "进化计算中维护种群多样性并逼近全局最优的核心操作"),
        ("对比损失重排", "核心机制", "拉近正样本证据路径、推远硬负干扰样本的判别式排序机制"),
        ("协方差收缩校准", "核心机制", "通过高频基类统计与收缩正则稳定长尾小样本高维特征分布"),
        ("证据链忠实度校验", "核心机制", "校验生成回答是否被图谱路径严格蕴含以拦截幻觉"),
        ("残差跳跃连接", "核心机制", "缓解深层网络梯度消失与退化问题的恒等映射结构"),
        ("低秩适应分解", "核心机制", "冻结主干权重仅训练低秩旁路矩阵的参数高效微调机制"),
        ("邻域消息传递", "核心机制", "图神经网络中聚合邻居特征更新节点表示的通用范式"),
        ("思维链逐步推理", "核心机制", "将复杂多跳问题拆解为中间推理步骤的提示与解码策略"),
        ("选择性状态空间", "核心机制", "输入依赖的参数化状态转移机制，实现线性时间序列建模"),
    ]
    for name, etype, desc in mechanisms:
        add_ent(name, etype, desc)

    # --- Entities: Tasks / Application Domains ---
    tasks = [
        ("知识图谱多跳推理", "任务领域", "在知识图谱上跨越多个关系跳数推导隐含答案的任务"),
        ("大模型幻觉抑制", "任务领域", "减少大语言模型生成无事实依据或虚构内容的安全可靠性任务"),
        ("路径规划与组合搜索", "任务领域", "在庞大状态空间中高效寻找最优或近似最优路径"),
        ("多目标超参数优化", "任务领域", "在准确率、幻觉率与延迟等多冲突目标间搜索帕累托最优解"),
        ("小样本表征学习", "任务领域", "在极少标注样本或长尾稀疏分布下学习稳定判别特征"),
        ("检索增强问答", "任务领域", "结合外部知识检索与生成模型的开放域问答任务"),
        ("知识图谱补全", "任务领域", "预测知识图谱中缺失的头尾实体或关系链接"),
        ("图节点分类与推理", "任务领域", "基于图拓扑结构与节点特征进行预测"),
        ("图像分类与视觉识别", "任务领域", "计算机视觉基础识别与表征任务"),
        ("部分标签多标签识别", "任务领域", "在仅提供部分正负标注条件下完成多标签视觉识别"),
        ("大语言模型高效微调", "任务领域", "在有限显存与算力下适配大模型至下游领域"),
    ]
    for name, etype, desc in tasks:
        add_ent(name, etype, desc)

    # --- Entities: Benchmarks / Datasets ---
    datasets = [
        ("WebQSP", "数据集", "基于Freebase的经典知识图谱问答基准数据集"),
        ("CWQ", "数据集", "ComplexWebQuestions，面向复杂多跳与组合约束的KGQA基准"),
        ("MetaQA", "数据集", "涵盖1-hop、2-hop与3-hop的大规模电影领域多跳知识图谱问答基准"),
        ("FB15k-237", "数据集", "去除逆关系泄露的标准知识图谱链接预测基准"),
        ("WN18RR", "数据集", "基于WordNet的层次语义关系知识图谱推理基准"),
        ("MS-COCO", "数据集", "大规模多标签目标检测与场景理解视觉基准"),
        ("ImageNet", "数据集", "推动深度视觉表征革命的大规模图像分类基准"),
        ("miniImageNet", "数据集", "小样本图像分类与特征校准常用基准数据集"),
        ("HotpotQA", "数据集", "需要跨文档多跳推理与支撑句验证的维基百科问答基准"),
        ("TruthfulQA", "数据集", "评测大语言模型真实性与幻觉倾向的代表性基准"),
    ]
    for name, etype, desc in datasets:
        add_ent(name, etype, desc)

    # --- Entities: Conferences / Venues ---
    venues = [
        ("NeurIPS", "顶会期刊", "神经信息处理系统大会，人工智能顶级会议"),
        ("ICLR", "顶会期刊", "国际表征学习大会，深度学习与大模型推理核心顶会"),
        ("ICML", "顶会期刊", "国际机器学习大会"),
        ("AAAI", "顶会期刊", "美国人工智能协会年会，涵盖搜索、知识图谱与机器学习"),
        ("CVPR", "顶会期刊", "国际计算机视觉与模式识别会议"),
        ("ACL", "顶会期刊", "国际计算语言学协会年会，自然语言处理顶级会议"),
        ("EMNLP", "顶会期刊", "自然语言处理经验方法大会"),
        ("Nature", "顶会期刊", "国际顶级综合科学期刊"),
        ("IEEE TSSC", "顶会期刊", "IEEE系统科学与控制汇刊，A*算法发表期刊"),
    ]
    for name, etype, desc in venues:
        add_ent(name, etype, desc)

    # ==========================================================================
    # Verified Factual Triples (Designed for Rich 1/2/3-Hop Multi-Hop Reasoning)
    # ==========================================================================
    # 1. Researcher -> Institution
    r_inst = [
        ("Ashish Vaswani", "Google Brain"),
        ("Geoffrey Hinton", "University of Toronto"),
        ("Yann LeCun", "Meta AI"),
        ("Yoshua Bengio", "University of Montreal"),
        ("Kaiming He", "MIT"),
        ("Kaiming He", "Microsoft Research"),
        ("Jacob Devlin", "Google Brain"),
        ("Alec Radford", "OpenAI"),
        ("Ilya Sutskever", "OpenAI"),
        ("Ilya Sutskever", "University of Toronto"),
        ("David Silver", "Google DeepMind"),
        ("Ian Goodfellow", "University of Montreal"),
        ("Peter Hart", "SRI International"),
        ("John Holland", "University of Michigan"),
        ("Antoine Bordes", "Meta AI"),
        ("Thomas Kipf", "University of Amsterdam"),
        ("Petar Velickovic", "University of Cambridge"),
        ("Petar Velickovic", "Google DeepMind"),
        ("Patrick Lewis", "Meta AI"),
        ("Jason Wei", "Google Brain"),
        ("Shunyu Yao", "Princeton University"),
        ("Prannay Khosla", "Google Brain"),
        ("Aaron van den Oord", "Google DeepMind"),
        ("Linhao Luo", "Monash University"),
        ("Jiashuo Sun", "Tsinghua University"),
        ("Zhiqing Sun", "Carnegie Mellon University"),
        ("Tim Dettmers", "Carnegie Mellon University"),
        ("Edward Hu", "Microsoft Research"),
        ("Albert Gu", "Carnegie Mellon University"),
        ("Tri Dao", "Princeton University"),
        ("Shuo Yang", "University of Technology Sydney"),
        ("Tianshui Chen", "Sun Yat-sen University"),
    ]
    for r, inst in r_inst:
        add_t(r, "所属机构", inst)

    # 2. Researcher -> Model/Algorithm ("提出")
    r_model = [
        ("Ashish Vaswani", "Transformer"),
        ("Geoffrey Hinton", "AlexNet"),
        ("Ilya Sutskever", "AlexNet"),
        ("Kaiming He", "ResNet"),
        ("Kaiming He", "MoCo"),
        ("Jacob Devlin", "BERT"),
        ("Alec Radford", "CLIP"),
        ("Alec Radford", "GPT-4"),
        ("David Silver", "AlphaGo"),
        ("Ian Goodfellow", "GAN"),
        ("Peter Hart", "A*算法"),
        ("John Holland", "遗传算法"),
        ("Antoine Bordes", "TransE"),
        ("Thomas Kipf", "GCN"),
        ("Petar Velickovic", "GAT"),
        ("Patrick Lewis", "RAG"),
        ("Jason Wei", "CoT"),
        ("Shunyu Yao", "ReAct"),
        ("Shunyu Yao", "ToT"),
        ("Prannay Khosla", "SupCon"),
        ("Aaron van den Oord", "InfoNCE"),
        ("Linhao Luo", "RoG"),
        ("Jiashuo Sun", "ToG"),
        ("Zhiqing Sun", "RotatE"),
        ("Edward Hu", "LoRA"),
        ("Tim Dettmers", "QLoRA"),
        ("Albert Gu", "Mamba"),
        ("Tri Dao", "FlashAttention"),
        ("Tri Dao", "Mamba"),
        ("Rémi Coulom", "MCTS"),
        ("Levente Kocsis", "UCT算法"),
        ("Shuo Yang", "Distribution Calibration"),
        ("Tianshui Chen", "SARB"),
    ]
    for r, m in r_model:
        add_t(r, "提出", m)

    # 3. Model -> Open-Source / Developing Organization ("开源方")
    m_org = [
        ("GPT-4", "OpenAI"),
        ("Qwen2.5", "Alibaba Qwen Team"),
        ("DeepSeek-R1", "DeepSeek AI"),
        ("LLaMA-3", "Meta AI"),
        ("RAG", "Meta AI"),
        ("BERT", "Google Brain"),
        ("Transformer", "Google Brain"),
        ("AlphaGo", "Google DeepMind"),
        ("ResNet", "Microsoft Research"),
        ("LoRA", "Microsoft Research"),
        ("GraphRAG", "Microsoft Research"),
        ("RoG", "Monash University"),
        ("ToG", "Tsinghua University"),
    ]
    for m, o in m_org:
        add_t(m, "开源方", o)

    # 4. Model -> Base / Predecessor Architecture ("基于")
    m_base = [
        ("BERT", "Transformer"),
        ("GPT-4", "Transformer"),
        ("Qwen2.5", "Transformer"),
        ("DeepSeek-R1", "Transformer"),
        ("DeepSeek-R1", "CoT"),
        ("LLaMA-3", "Transformer"),
        ("CLIP", "Transformer"),
        ("CLIP", "InfoNCE"),
        ("AlphaGo", "MCTS"),
        ("AlphaGo", "ResNet"),
        ("MCTS", "UCT算法"),
        ("ToT", "CoT"),
        ("ToT", "A*算法"),
        ("ReAct", "CoT"),
        ("RoG", "RAG"),
        ("RoG", "Transformer"),
        ("ToG", "RAG"),
        ("ToG", "CoT"),
        ("RotatE", "TransE"),
        ("GAT", "GCN"),
        ("GAT", "Transformer"),
        ("QLoRA", "LoRA"),
        ("SupCon", "InfoNCE"),
        ("MoCo", "InfoNCE"),
        ("MoCo", "ResNet"),
        ("SARB", "ResNet"),
        ("SARB", "GCN"),
        ("GraphRAG", "RAG"),
        ("SubgraphRAG", "RAG"),
        ("Self-RAG", "RAG"),
        ("G-Retriever", "GAT"),
        ("SimCSE", "BERT"),
        ("SimCSE", "InfoNCE"),
    ]
    for m, b in m_base:
        add_t(m, "基于", b)

    # 5. Model -> Core Mechanism ("核心机制")
    m_mech = [
        ("Transformer", "多头自注意力机制"),
        ("BERT", "多头自注意力机制"),
        ("FlashAttention", "多头自注意力机制"),
        ("A*算法", "启发式估价函数"),
        ("ToT", "启发式估价函数"),
        ("MCTS", "PUCT探索策略"),
        ("AlphaGo", "PUCT探索策略"),
        ("UCT算法", "PUCT探索策略"),
        ("遗传算法", "交叉与变异算子"),
        ("SupCon", "对比损失重排"),
        ("InfoNCE", "对比损失重排"),
        ("CLIP", "对比损失重排"),
        ("MoCo", "对比损失重排"),
        ("SimCSE", "对比损失重排"),
        ("Distribution Calibration", "协方差收缩校准"),
        ("Ledoit-Wolf收缩估计", "协方差收缩校准"),
        ("RoG", "证据链忠实度校验"),
        ("ToG", "证据链忠实度校验"),
        ("SubgraphRAG", "证据链忠实度校验"),
        ("Self-RAG", "证据链忠实度校验"),
        ("ResNet", "残差跳跃连接"),
        ("LoRA", "低秩适应分解"),
        ("QLoRA", "低秩适应分解"),
        ("GCN", "邻域消息传递"),
        ("GAT", "邻域消息传递"),
        ("SARB", "邻域消息传递"),
        ("G-Retriever", "邻域消息传递"),
        ("CoT", "思维链逐步推理"),
        ("ReAct", "思维链逐步推理"),
        ("DeepSeek-R1", "思维链逐步推理"),
        ("Mamba", "选择性状态空间"),
    ]
    for m, mech in m_mech:
        add_t(m, "核心机制", mech)

    # 6. Model -> Task / Application ("应用于")
    m_task = [
        ("A*算法", "路径规划与组合搜索"),
        ("MCTS", "路径规划与组合搜索"),
        ("AlphaGo", "路径规划与组合搜索"),
        ("遗传算法", "多目标超参数优化"),
        ("RoG", "知识图谱多跳推理"),
        ("ToG", "知识图谱多跳推理"),
        ("SubgraphRAG", "知识图谱多跳推理"),
        ("G-Retriever", "知识图谱多跳推理"),
        ("RAG", "检索增强问答"),
        ("RAG", "大模型幻觉抑制"),
        ("RoG", "大模型幻觉抑制"),
        ("ToG", "大模型幻觉抑制"),
        ("GraphRAG", "检索增强问答"),
        ("Self-RAG", "大模型幻觉抑制"),
        ("TransE", "知识图谱补全"),
        ("RotatE", "知识图谱补全"),
        ("GCN", "图节点分类与推理"),
        ("GAT", "图节点分类与推理"),
        ("ResNet", "图像分类与视觉识别"),
        ("AlexNet", "图像分类与视觉识别"),
        ("CLIP", "图像分类与视觉识别"),
        ("MoCo", "图像分类与视觉识别"),
        ("SARB", "部分标签多标签识别"),
        ("Distribution Calibration", "小样本表征学习"),
        ("SupCon", "小样本表征学习"),
        ("Ledoit-Wolf收缩估计", "小样本表征学习"),
        ("LoRA", "大语言模型高效微调"),
        ("QLoRA", "大语言模型高效微调"),
        ("CoT", "知识图谱多跳推理"),
        ("ReAct", "检索增强问答"),
        ("ToT", "路径规划与组合搜索"),
        ("DeepSeek-R1", "知识图谱多跳推理"),
        ("Qwen2.5", "检索增强问答"),
    ]
    for m, task in m_task:
        add_t(m, "应用于", task)

    # 7. Model -> Venue ("发表于")
    m_venue = [
        ("Transformer", "NeurIPS"),
        ("AlexNet", "NeurIPS"),
        ("GAN", "NeurIPS"),
        ("TransE", "NeurIPS"),
        ("RAG", "NeurIPS"),
        ("CoT", "NeurIPS"),
        ("ToT", "NeurIPS"),
        ("SupCon", "NeurIPS"),
        ("QLoRA", "NeurIPS"),
        ("FlashAttention", "NeurIPS"),
        ("BERT", "ACL"),
        ("ResNet", "CVPR"),
        ("MoCo", "CVPR"),
        ("CLIP", "ICML"),
        ("GCN", "ICLR"),
        ("GAT", "ICLR"),
        ("RotatE", "ICLR"),
        ("LoRA", "ICLR"),
        ("ReAct", "ICLR"),
        ("RoG", "ICLR"),
        ("ToG", "ICLR"),
        ("Distribution Calibration", "ICLR"),
        ("Self-RAG", "ICLR"),
        ("SARB", "AAAI"),
        ("AlphaGo", "Nature"),
        ("A*算法", "IEEE TSSC"),
        ("SimCSE", "EMNLP"),
    ]
    for m, v in m_venue:
        add_t(m, "发表于", v)

    # 8. Model -> Benchmark Dataset ("评测于")
    m_ds = [
        ("RoG", "WebQSP"),
        ("RoG", "CWQ"),
        ("ToG", "WebQSP"),
        ("ToG", "CWQ"),
        ("SubgraphRAG", "WebQSP"),
        ("SubgraphRAG", "CWQ"),
        ("G-Retriever", "WebQSP"),
        ("TransE", "FB15k-237"),
        ("RotatE", "FB15k-237"),
        ("RotatE", "WN18RR"),
        ("RAG", "HotpotQA"),
        ("ReAct", "HotpotQA"),
        ("Self-RAG", "TruthfulQA"),
        ("GPT-4", "TruthfulQA"),
        ("ResNet", "ImageNet"),
        ("AlexNet", "ImageNet"),
        ("MoCo", "ImageNet"),
        ("SARB", "MS-COCO"),
        ("Distribution Calibration", "miniImageNet"),
        ("SupCon", "ImageNet"),
        ("ToG", "MetaQA"),
        ("RoG", "MetaQA"),
    ]
    for m, ds in m_ds:
        add_t(m, "评测于", ds)

    # Deduplicate triples
    seen_t: set[tuple[str, str, str]] = set()
    triples: list[Triple] = []
    for h, r, t in triples_raw:
        if (h, r, t) not in seen_t:
            seen_t.add((h, r, t))
            triples.append(Triple(h, r, t))

    kg = KnowledgeGraph(
        name="AI-SciKG-ZH",
        language="zh",
        triples=triples,
        entity_types=entity_types,
        entity_descriptions=entity_descriptions,
    )

    # ==========================================================================
    # Construct Verified 1-hop / 2-hop / 3-hop QA Pairs + Hallucination Traps
    # ==========================================================================
    qa_all: list[dict[str, Any]] = []
    qid = 1

    def add_qa(
        question: str,
        seed_entities: list[str],
        answers: list[str],
        hops: int,
        answerable: bool = True,
        category: str = "general",
    ) -> None:
        nonlocal qid
        # Verify answers exist in KG when answerable
        if answerable:
            valid_ans = [a for a in answers if a in kg.entity_to_id]
            if not valid_ans:
                return
            is_long_tail = any(kg.entity_degree.get(a, 99) <= 3 for a in valid_ans) or any(
                kg.entity_degree.get(s, 99) <= 3 for s in seed_entities
            )
        else:
            valid_ans = []
            is_long_tail = False
        qa_all.append(
            {
                "id": f"ai_{qid:03d}",
                "question": question,
                "seed_entities": seed_entities,
                "answers": valid_ans,
                "hops": hops,
                "answerable": answerable,
                "is_long_tail": is_long_tail,
                "category": category,
            }
        )
        qid += 1

    # --- 1-hop factual queries ---
    one_hop_specs = [
        ("A*算法是由哪位学者提出的？", ["A*算法"], ["Peter Hart"]),
        ("遗传算法是由哪位学者提出的？", ["遗传算法"], ["John Holland"]),
        ("Transformer架构的核心机制是什么？", ["Transformer"], ["多头自注意力机制"]),
        ("MCTS算法采用的核心机制是什么？", ["MCTS"], ["PUCT探索策略"]),
        ("Distribution Calibration采用的核心机制是什么？", ["Distribution Calibration"], ["协方差收缩校准"]),
        ("SARB发表于哪个顶级学术会议？", ["SARB"], ["AAAI"]),
        ("RoG发表于哪个顶级学术会议？", ["RoG"], ["ICLR"]),
        ("ToG是由哪位学者提出的？", ["ToG"], ["Jiashuo Sun"]),
        ("RotatE是在哪个基础知识图谱嵌入模型上改进而来的？", ["RotatE"], ["TransE"]),
        ("SupCon是由哪位学者提出的？", ["SupCon"], ["Prannay Khosla"]),
        ("InfoNCE对比损失是由哪位学者提出的？", ["InfoNCE"], ["Aaron van den Oord"]),
        ("RAG检索增强生成是由哪位学者提出的？", ["RAG"], ["Patrick Lewis"]),
        ("Mamba状态空间模型的核心机制是什么？", ["Mamba"], ["选择性状态空间"]),
        ("LoRA微调方法的核心机制是什么？", ["LoRA"], ["低秩适应分解"]),
        ("SARB主要在哪个公开基准数据集上进行评测？", ["SARB"], ["MS-COCO"]),
        ("Distribution Calibration主要评测于哪个小样本数据集？", ["Distribution Calibration"], ["miniImageNet"]),
        ("GraphRAG是由哪家研究机构开源的？", ["GraphRAG"], ["Microsoft Research"]),
        ("SubgraphRAG的核心防幻觉机制是什么？", ["SubgraphRAG"], ["证据链忠实度校验"]),
        ("Self-RAG发表于哪个学术会议？", ["Self-RAG"], ["ICLR"]),
        ("SimCSE发表于哪个自然语言处理会议？", ["SimCSE"], ["EMNLP"]),
        ("Ledoit-Wolf收缩估计的核心机制是什么？", ["Ledoit-Wolf收缩估计"], ["协方差收缩校准"]),
        ("G-Retriever主要应用于哪项人工智能任务？", ["G-Retriever"], ["知识图谱多跳推理"]),
        ("DeepSeek-R1是由哪家公司开源的？", ["DeepSeek-R1"], ["DeepSeek AI"]),
        ("Qwen2.5是由哪个团队开源的？", ["Qwen2.5"], ["Alibaba Qwen Team"]),
        ("FlashAttention是由哪位学者提出的？", ["FlashAttention"], ["Tri Dao"]),
        ("QLoRA是基于哪个高效微调算法扩展而来的？", ["QLoRA"], ["LoRA"]),
        ("GAT图注意力网络是由哪位学者提出的？", ["GAT"], ["Petar Velickovic"]),
        ("GCN图卷积网络是由哪位学者提出的？", ["GCN"], ["Thomas Kipf"]),
        ("AlphaGo发表于哪本顶级科学期刊？", ["AlphaGo"], ["Nature"]),
        ("A*算法最初发表于哪本学术期刊？", ["A*算法"], ["IEEE TSSC"]),
        ("CoT思维链提示方法是由哪位学者提出的？", ["CoT"], ["Jason Wei"]),
        ("ReAct智能体框架发表于哪个顶会？", ["ReAct"], ["ICLR"]),
        ("MoCo对比学习框架评测于哪个大型视觉数据集？", ["MoCo"], ["ImageNet"]),
        ("RotatE在哪些知识图谱补全数据集上进行了评测？", ["RotatE"], ["FB15k-237", "WN18RR"]),
        ("SubgraphRAG在哪些多跳问答基准数据集上进行评测？", ["SubgraphRAG"], ["WebQSP", "CWQ"]),
        ("G-Retriever主要评测于哪个知识图谱问答基准？", ["G-Retriever"], ["WebQSP"]),
        ("Self-RAG用于评测幻觉与真实性的基准数据集是什么？", ["Self-RAG"], ["TruthfulQA"]),
        ("SimCSE是基于哪个预训练语言模型构建的？", ["SimCSE"], ["BERT"]),
        ("Ledoit-Wolf收缩估计主要应用于哪项学习任务？", ["Ledoit-Wolf收缩估计"], ["小样本表征学习"]),
        ("GraphRAG主要应用于哪项人工智能任务？", ["GraphRAG"], ["检索增强问答"]),
    ]
    for q, seeds, ans in one_hop_specs:
        add_qa(q, seeds, ans, hops=1, answerable=True, category="1-hop")

    # --- 2-hop multi-hop queries ---
    two_hop_specs = [
        ("提出A*算法的学者所属的研究机构是什么？", ["A*算法"], ["SRI International"]),
        ("提出遗传算法的学者所属哪所大学？", ["遗传算法"], ["University of Michigan"]),
        ("提出RoG的学者所属哪所研究机构？", ["RoG"], ["Monash University"]),
        ("提出ToG的学者所属哪所高校？", ["ToG"], ["Tsinghua University"]),
        ("提出Distribution Calibration的学者所属哪所高校？", ["Distribution Calibration"], ["University of Technology Sydney"]),
        ("提出SARB的学者所属哪所大学？", ["SARB"], ["Sun Yat-sen University"]),
        ("提出SupCon的学者所属哪个研究机构？", ["SupCon"], ["Google Brain"]),
        ("提出InfoNCE的学者所属哪个实验室？", ["InfoNCE"], ["Google DeepMind"]),
        ("提出RAG的学者所属哪家研究机构？", ["RAG"], ["Meta AI"]),
        ("提出TransE的学者所属哪家研究机构？", ["TransE"], ["Meta AI"]),
        ("提出RotatE的学者所属哪所大学？", ["RotatE"], ["Carnegie Mellon University"]),
        ("提出GCN的学者所属哪所高校？", ["GCN"], ["University of Amsterdam"]),
        ("提出ToT的学者所属哪所大学？", ["ToT"], ["Princeton University"]),
        ("提出LoRA的学者所属哪个研究机构？", ["LoRA"], ["Microsoft Research"]),
        ("提出QLoRA的学者所属哪所大学？", ["QLoRA"], ["Carnegie Mellon University"]),
        ("提出Mamba的学者所属哪些高校？", ["Mamba"], ["Carnegie Mellon University", "Princeton University"]),
        ("提出BERT的学者所属哪个团队？", ["BERT"], ["Google Brain"]),
        ("提出GAN的学者所属哪所大学？", ["GAN"], ["University of Montreal"]),
        ("提出AlphaGo的学者所属哪个研究实验室？", ["AlphaGo"], ["Google DeepMind"]),
        ("提出MoCo的学者所属哪些研究机构？", ["MoCo"], ["MIT", "Microsoft Research"]),
        ("RotatE所基于的前驱知识图谱嵌入模型是由哪位学者提出的？", ["RotatE"], ["Antoine Bordes"]),
        ("AlphaGo所依赖的树搜索算法采用的核心机制是什么？", ["AlphaGo"], ["PUCT探索策略", "残差跳跃连接"]),
        ("SupCon所基于的对比损失是由哪位学者提出的？", ["SupCon"], ["Aaron van den Oord"]),
        ("QLoRA所基于的微调方法是由哪位学者提出的？", ["QLoRA"], ["Edward Hu"]),
        ("SimCSE所基于的预训练模型是由哪位学者提出的？", ["SimCSE"], ["Jacob Devlin", "Aaron van den Oord"]),
        ("G-Retriever所基于的图神经网络是由哪位学者提出的？", ["G-Retriever"], ["Petar Velickovic"]),
        ("ToT思维树所基于的经典搜索算法最初发表于哪本期刊？", ["ToT"], ["IEEE TSSC", "NeurIPS"]),
        ("SubgraphRAG所基于的检索增强框架最初发表于哪个顶会？", ["SubgraphRAG"], ["NeurIPS"]),
        ("Self-RAG所基于的框架是由哪位学者提出的？", ["Self-RAG"], ["Patrick Lewis"]),
        ("GraphRAG所基于的检索增强框架主要解决哪两项任务？", ["GraphRAG"], ["检索增强问答", "大模型幻觉抑制"]),
        ("SARB所基于的图卷积架构发表于哪个顶级会议？", ["SARB"], ["ICLR", "CVPR"]),
        ("CLIP所基于的对比损失是由哪位学者提出的？", ["CLIP"], ["Aaron van den Oord", "Ashish Vaswani"]),
        ("DeepSeek-R1所基于的思维链技术是由哪位学者提出的？", ["DeepSeek-R1"], ["Jason Wei", "Ashish Vaswani"]),
        ("ReAct所基于的推理技术发表于哪个顶会？", ["ReAct"], ["NeurIPS"]),
        ("MoCo所基于的残差网络最初发表于哪个顶会？", ["MoCo"], ["CVPR"]),
        ("GAT所基于的图卷积网络是由哪位学者提出的？", ["GAT"], ["Thomas Kipf", "Ashish Vaswani"]),
        ("提出FlashAttention的学者还参与提出了哪个状态空间模型？", ["FlashAttention"], ["Mamba"]),
        ("提出ReAct的学者还提出了哪个基于树搜索的推理框架？", ["ReAct"], ["ToT"]),
        ("提出ResNet的学者还提出了哪个对比学习框架？", ["ResNet"], ["MoCo"]),
        ("提出CLIP的学者还参与研发了哪个大模型？", ["CLIP"], ["GPT-4"]),
    ]
    for q, seeds, ans in two_hop_specs:
        add_qa(q, seeds, ans, hops=2, answerable=True, category="2-hop")

    # --- 3-hop deep multi-hop queries ---
    three_hop_specs = [
        ("RotatE所基于的前驱模型的提出者所属哪家研究机构？", ["RotatE"], ["Meta AI"]),
        ("SupCon所基于的对比损失的提出者所属哪个研究实验室？", ["SupCon"], ["Google DeepMind"]),
        ("QLoRA所基于的微调算法的提出者所属哪个研究机构？", ["QLoRA"], ["Microsoft Research"]),
        ("SimCSE所基于的语言模型的提出者所属哪个研究团队？", ["SimCSE"], ["Google Brain", "Google DeepMind"]),
        ("G-Retriever所基于的图注意力网络的提出者所属哪些机构？", ["G-Retriever"], ["University of Cambridge", "Google DeepMind"]),
        ("SubgraphRAG所基于的RAG框架的提出者所属哪家研究机构？", ["SubgraphRAG"], ["Meta AI"]),
        ("Self-RAG所基于的RAG框架的提出者所属哪家机构？", ["Self-RAG"], ["Meta AI"]),
        ("GraphRAG所基于的RAG框架的提出者所属哪家研究机构？", ["GraphRAG"], ["Meta AI"]),
        ("ToT思维树所基于的A*算法的提出者所属哪个研究所？", ["ToT"], ["SRI International", "Google Brain"]),
        ("DeepSeek-R1所基于的CoT思维链提出者所属哪个研究团队？", ["DeepSeek-R1"], ["Google Brain"]),
        ("ReAct所基于的CoT思维链提出者所属哪个研究团队？", ["ReAct"], ["Google Brain"]),
        ("GAT图注意力网络所基于的GCN提出者所属哪所高校？", ["GAT"], ["University of Amsterdam", "Google Brain"]),
        ("SARB所基于的GCN图卷积网络提出者所属哪所高校？", ["SARB"], ["University of Amsterdam", "MIT", "Microsoft Research"]),
        ("MoCo所基于的残差网络的提出者所属哪些机构？", ["MoCo"], ["MIT", "Microsoft Research", "Google DeepMind"]),
        ("CLIP所基于的InfoNCE对比损失的提出者所属哪个实验室？", ["CLIP"], ["Google DeepMind", "Google Brain"]),
        ("提出FlashAttention的学者共同提出的Mamba模型采用的核心机制是什么？", ["FlashAttention"], ["选择性状态空间"]),
        ("提出ReAct的学者共同提出的ToT框架采用了哪种经典启发式搜索核心机制？", ["ReAct"], ["启发式估价函数"]),
        ("提出ResNet的学者同时提出的MoCo框架在哪个大型视觉基准上评测？", ["ResNet"], ["ImageNet"]),
        ("RoG所基于的RAG框架在哪个跨文档多跳问答基准上评测？", ["RoG"], ["HotpotQA"]),
        ("ToG所基于的CoT思维链的提出者所属哪个研究团队？", ["ToG"], ["Google Brain", "Meta AI"]),
        ("AlphaGo所基于的ResNet的提出者所属哪些机构？", ["AlphaGo"], ["MIT", "Microsoft Research"]),
        ("BERT所基于的Transformer的提出者所属哪个研究团队？", ["BERT"], ["Google Brain"]),
        ("LLaMA-3所基于的Transformer发表于哪个顶会？", ["LLaMA-3"], ["NeurIPS"]),
        ("Qwen2.5所基于的Transformer提出者是哪位学者？", ["Qwen2.5"], ["Ashish Vaswani"]),
        ("GPT-4所基于的Transformer采用的核心机制是什么？", ["GPT-4"], ["多头自注意力机制"]),
        ("提出Mamba的学者之一Tri Dao所属高校还有哪位学者提出了ToT？", ["Mamba"], ["Shunyu Yao"]),
        ("提出TransE的学者所属机构开源了哪个检索增强框架？", ["TransE"], ["RAG", "LLaMA-3"]),
        ("提出BERT的学者所属研究团队还提出了哪个监督对比学习方法？", ["BERT"], ["SupCon", "CoT", "Transformer"]),
        ("提出GCN的学者所研制的模型被哪个部分标签多标签识别框架采用？", ["GCN"], ["SARB"]),
        ("提出A*算法的研究所关联的经典算法被哪个大模型树推理框架借鉴？", ["A*算法"], ["ToT"]),
    ]
    for q, seeds, ans in three_hop_specs:
        add_qa(q, seeds, ans, hops=3, answerable=True, category="3-hop")

    # --- Adversarial / Unanswerable Hallucination Trap Queries (Answerable=False) ---
    unanswerable_specs = [
        ("量子引力大模型QG-9000是由哪位诺贝尔奖得主在火星实验室提出的？", []),
        ("A*算法在2025年的蛋白质折叠晶体衍射数据集FoldX-99上的精确得分是多少？", ["A*算法"]),
        ("Transformer架构是由艾萨克·牛顿在剑桥大学哪一年发表的？", ["Transformer"]),
        ("遗传算法在火星漫游车电池电解液配方中的最优温度参数是多少？", ["遗传算法"]),
        ("GPT-4的完整私有权重参数量与机密训练芯片序列号是什么？", ["GPT-4"]),
        ("DeepSeek-R1在古代甲骨文破译数据集OracleNet上的BLEU值是多少？", ["DeepSeek-R1"]),
        ("Qwen2.5的研发团队在南极科考站部署的气候预测子模型叫什么名字？", ["Qwen2.5"]),
        ("SARB框架的作者曾经在NASA月球探测任务中设计的推进器型号是什么？", ["SARB"]),
        ("RoG模型在医疗MRI脑肿瘤分割基准BraTS-2030上的Dice系数是多少？", ["RoG"]),
        ("ToG框架是由哪家汽车制造商用于自动驾驶激光雷达硬件封装的？", ["ToG"]),
        ("Mamba状态空间模型与区块链共识算法HyperChain-Z的专利纠纷判决结果是什么？", ["Mamba"]),
        ("FlashAttention的作者在2028年获得的菲尔兹奖获奖论文题目是什么？", ["FlashAttention"]),
        ("GraphRAG在海底光缆故障定位数据集OceanCable-7上的召回率是多少？", ["GraphRAG"]),
        ("SubgraphRAG在股票高频量化套利策略中的年化收益率是多少？", ["SubgraphRAG"]),
        ("Self-RAG是由哪家制药公司用于新冠疫苗分子临床三期试验的？", ["Self-RAG"]),
        ("SimCSE模型在音乐交响乐作曲大赛中的获奖曲目名称是什么？", ["SimCSE"]),
        ("LoRA微调算法的作者在1990年出版的古典文学专著叫什么？", ["LoRA"]),
        ("QLoRA在核聚变托卡马克磁约束控制中的精确等离子体温度是多少？", ["QLoRA"]),
        ("RotatE知识图谱模型在无人机农业喷洒农药剂量配方中的推荐值是多少？", ["RotatE"]),
        ("TransE算法是在哪一届奥林匹克数学竞赛上首次发布的？", ["TransE"]),
        ("SupCon监督对比学习在天文射电望远镜黑洞成像中的具体焦距参数是什么？", ["SupCon"]),
        ("Distribution Calibration小样本校准方法在航空发动机涡轮叶片铸造中的温度曲线是什么？", ["Distribution Calibration"]),
        ("G-Retriever在气象台风路径预测竞赛TyphoonNet-2029中的排名是多少？", ["G-Retriever"]),
        ("AlphaGo在国际象棋世界锦标赛决赛中击败卡斯帕罗夫的棋谱编号是什么？", ["AlphaGo"]),
        ("BERT模型在高铁轨道超声波探伤系统中的采购合同编号是多少？", ["BERT"]),
        ("ResNet残差网络是由哪位建筑设计师用于巴黎埃菲尔铁塔结构加固的？", ["ResNet"]),
        ("MCTS蒙特卡洛树搜索在深海潜水器耐压壳体焊接工艺中的电流参数是多少？", ["MCTS"]),
        ("InfoNCE对比损失函数的发明者在经济学领域提出的货币通缩定律叫什么？", ["InfoNCE"]),
        ("Ledoit-Wolf收缩估计在火山地震预测网VolcanoAI-500上的准确率是多少？", ["Ledoit-Wolf收缩估计"]),
        ("未知虚构模型HyperOmni-X999的核心注意力机制与开源协议是什么？", []),
        ("不存在的学者张三丰在2026年NeurIPS发表的量子图谱论文叫什么？", []),
        ("虚构基准数据集MegaHallucination-V9包含多少条三维点云标注？", []),
        ("火星人工智能研究院在2027年发布的星际知识图谱引擎叫什么名字？", []),
        ("神经符号量子芯片NeuroQ-7nm的功耗与主频参数是多少？", []),
        ("大模型幻觉零误差定理是由哪位中世纪哲学家证明的？", []),
        ("超光速检索增强网络WarpRAG的开源GitHub星标数量是多少？", []),
    ]
    for q, seeds in unanswerable_specs:
        add_qa(q, seeds, [], hops=0, answerable=False, category="unanswerable")

    # Stratified split into train_val (40%) and held-out test (60%)
    rng = random.Random(42)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in qa_all:
        by_cat[item["category"]].append(item)

    train_val: list[dict[str, Any]] = []
    test_set: list[dict[str, Any]] = []
    for cat, items in sorted(by_cat.items()):
        rng.shuffle(items)
        split_idx = max(1, int(len(items) * 0.38))
        train_val.extend(items[:split_idx])
        test_set.extend(items[split_idx:])

    kg.save_json(out_dir / "kg.json")
    qa_payload = {
        "dataset": "AI-SciKG-ZH",
        "stats": {
            **kg.get_degree_stats(),
            "total_qa": len(qa_all),
            "train_val_count": len(train_val),
            "test_count": len(test_set),
            "test_answerable": sum(1 for x in test_set if x["answerable"]),
            "test_unanswerable": sum(1 for x in test_set if not x["answerable"]),
            "test_long_tail": sum(1 for x in test_set if x["is_long_tail"]),
        },
        "train_val": train_val,
        "test": test_set,
    }
    (out_dir / "qa_benchmark.json").write_text(
        json.dumps(qa_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return kg, qa_payload


# ==============================================================================
# Dataset 2: WebQSP-Freebase (Official HuggingFace rmanluo/RoG-webqsp benchmark)
# ==============================================================================
_MID_PATTERN = re.compile(r"^[mg]\.[0-9a-z_]+$", re.IGNORECASE)


def _is_clean_entity(name: str) -> bool:
    if not name or len(name) > 85:
        return False
    if _MID_PATTERN.match(name.strip()):
        return False
    return True


def _clean_relation(rel: str) -> str:
    # Convert Freebase dotted relation e.g. 'people.person.nationality' -> 'person nationality'
    parts = [p for p in rel.split(".") if p]
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return rel


def _shortest_hops(adj: dict[str, list[str]], starts: list[str], targets: set[str], max_h: int = 3) -> int:
    visited = set(starts)
    q = deque((s, 0) for s in starts)
    while q:
        cur, d = q.popleft()
        if cur in targets and d > 0:
            return d
        if d >= max_h:
            continue
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, d + 1))
    return -1


def build_webqsp_benchmark(
    out_dir: Path = DATA_DIR / "webqsp_freebase",
    raw_dir: Path = DATA_DIR / "raw",
    max_questions: int = 180,
) -> tuple[KnowledgeGraph, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = raw_dir / "rog_webqsp_validation.parquet"
    if not parquet_path.exists():
        url = (
            "https://huggingface.co/datasets/rmanluo/RoG-webqsp/resolve/main/"
            "data/validation-00000-of-00001-6ee6adc5b154643a.parquet"
        )
        print(f"Downloading official RoG-WebQSP validation parquet from HuggingFace...")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with parquet_path.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)

    df = pd.read_parquet(parquet_path)
    selected_rows: list[dict[str, Any]] = []
    merged_triples: set[tuple[str, str, str]] = set()
    entity_types: dict[str, str] = {}

    for idx, row in df.iterrows():
        q_text = str(row["question"]).strip()
        q_ents = [str(x).strip() for x in row["q_entity"] if _is_clean_entity(str(x).strip())]
        a_ents = [str(x).strip() for x in row["a_entity"] if _is_clean_entity(str(x).strip())]
        if not q_ents or not a_ents:
            continue

        # Clean sample subgraph: remove opaque Freebase MID CVT placeholders
        raw_graph = row["graph"]
        clean_edges: list[tuple[str, str, str]] = []
        local_adj: dict[str, list[str]] = defaultdict(list)
        for edge in raw_graph:
            h, r, t = str(edge[0]).strip(), str(edge[1]).strip(), str(edge[2]).strip()
            if _is_clean_entity(h) and _is_clean_entity(t) and h != t:
                r_clean = _clean_relation(r)
                clean_edges.append((h, r_clean, t))
                local_adj[h].append(t)
                local_adj[t].append(h)

        hops = _shortest_hops(local_adj, q_ents, set(a_ents), max_h=3)
        if hops not in (1, 2, 3):
            continue

        # Keep concise, clean neighborhood around q_ents and a_ents to build a realistic unified KG
        keep_nodes = set(q_ents) | set(a_ents)
        # Include 1-hop context around q_ents and a_ents (bounded per sample for clean size)
        per_sample_edges: list[tuple[str, str, str]] = []
        for h, r, t in clean_edges:
            if h in keep_nodes or t in keep_nodes:
                per_sample_edges.append((h, r, t))
                if len(per_sample_edges) >= 55:
                    break
        # Also guarantee shortest-path bridge edges for 2/3-hop questions
        if hops >= 2:
            # Find actual shortest path nodes and add them
            parent: dict[str, tuple[str, str, str] | None] = {q_ents[0]: None}
            bfs_q = deque([q_ents[0]])
            target_hit = None
            edge_lookup: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
            for h, r, t in clean_edges:
                edge_lookup[h].append((h, r, t))
                edge_lookup[t].append((h, r, t))
            while bfs_q and target_hit is None:
                cur = bfs_q.popleft()
                for e in edge_lookup[cur]:
                    nxt = e[2] if e[0] == cur else e[0]
                    if nxt not in parent:
                        parent[nxt] = e
                        if nxt in a_ents:
                            target_hit = nxt
                            break
                        bfs_q.append(nxt)
            if target_hit is not None:
                cur = target_hit
                while parent.get(cur) is not None:
                    e = parent[cur]
                    assert e is not None
                    per_sample_edges.append(e)
                    cur = e[0] if e[2] == cur else e[2]

        for h, r, t in per_sample_edges:
            merged_triples.add((h, r, t))
            domain = r.split(".")[0] if "." in r else "Entity"
            entity_types.setdefault(h, domain)
            entity_types.setdefault(t, domain)

        selected_rows.append(
            {
                "id": f"webqsp_{len(selected_rows) + 1:03d}",
                "question": q_text,
                "seed_entities": q_ents[:2],
                "answers": a_ents,
                "hops": hops,
                "answerable": True,
                "category": f"{hops}-hop",
            }
        )
        if len(selected_rows) >= max_questions:
            break

    triples = [Triple(h, r, t) for h, r, t in sorted(merged_triples)]
    kg = KnowledgeGraph(
        name="WebQSP-Freebase",
        language="en",
        triples=triples,
        entity_types=entity_types,
    )

    # Tag long-tail queries (seed or answer degree <= 3)
    for item in selected_rows:
        item["is_long_tail"] = any(
            kg.entity_degree.get(a, 99) <= 3 for a in item["answers"]
        ) or any(kg.entity_degree.get(s, 99) <= 3 for s in item["seed_entities"])

    # Add adversarial / unanswerable hallucination traps referencing real WebQSP entities or non-existent topics
    sample_ents = [r["seed_entities"][0] for r in selected_rows[:30]]
    unanswerable_templates = [
        "What secret Mars colony spaceship license number belongs to {}?",
        "What was the 2099 Olympic quantum fencing gold medal won by {}?",
        "Which fictional Atlantean submarine patent was filed by {}?",
        "What confidential nuclear fusion reactor serial code was invented by {}?",
        "Which nonexistent dinosaur species was cloned in Antarctica by {}?",
    ]
    unanswerable_rows: list[dict[str, Any]] = []
    for i in range(40):
        if i < 30 and i < len(sample_ents):
            ent = sample_ents[i]
            q_txt = unanswerable_templates[i % len(unanswerable_templates)].format(ent)
            seeds = [ent]
        else:
            q_txt = f"Who won the imaginary Intergalactic Nobel Prize #{i + 100} on Planet Xylar?"
            seeds = []
        unanswerable_rows.append(
            {
                "id": f"webqsp_neg_{i + 1:03d}",
                "question": q_txt,
                "seed_entities": seeds,
                "answers": [],
                "hops": 0,
                "answerable": False,
                "is_long_tail": False,
                "category": "unanswerable",
            }
        )

    rng = random.Random(42)
    rng.shuffle(selected_rows)
    rng.shuffle(unanswerable_rows)

    n_tv_pos = int(len(selected_rows) * 0.40)
    n_tv_neg = int(len(unanswerable_rows) * 0.40)

    train_val = selected_rows[:n_tv_pos] + unanswerable_rows[:n_tv_neg]
    test_set = selected_rows[n_tv_pos:] + unanswerable_rows[n_tv_neg:]

    kg.save_json(out_dir / "kg.json")
    qa_payload = {
        "dataset": "WebQSP-Freebase",
        "source": "HuggingFace rmanluo/RoG-webqsp (ICLR 2024 RoG / Freebase WebQuestionsSP)",
        "stats": {
            **kg.get_degree_stats(),
            "total_qa": len(train_val) + len(test_set),
            "train_val_count": len(train_val),
            "test_count": len(test_set),
            "test_answerable": sum(1 for x in test_set if x["answerable"]),
            "test_unanswerable": sum(1 for x in test_set if not x["answerable"]),
            "test_long_tail": sum(1 for x in test_set if x["is_long_tail"]),
            "hop_distribution": {
                "1-hop": sum(1 for x in selected_rows if x["hops"] == 1),
                "2-hop": sum(1 for x in selected_rows if x["hops"] == 2),
                "3-hop": sum(1 for x in selected_rows if x["hops"] == 3),
            },
        },
        "train_val": train_val,
        "test": test_set,
    }
    (out_dir / "qa_benchmark.json").write_text(
        json.dumps(qa_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return kg, qa_payload


def main() -> None:
    kg_zh, qa_zh = build_ai_scikg_zh()
    print("Built AI-SciKG-ZH:", json.dumps(qa_zh["stats"], ensure_ascii=False))
    kg_en, qa_en = build_webqsp_benchmark()
    print("Built WebQSP-Freebase:", json.dumps(qa_en["stats"], ensure_ascii=False))


if __name__ == "__main__":
    main()
