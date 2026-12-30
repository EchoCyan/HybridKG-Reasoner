"""LLM Semantic Guidance (Local PyTorch / OpenAI-compatible API / Grounded Symbolic)
and Evidence-Grounded Hallucination Suppression Gate.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

import torch

from .search import ReasoningPath


@dataclass
class HallucinationAudit:
    abstained: bool
    evidence_confidence: float
    contrastive_margin: float
    grounding_ratio: float
    risk_level: str  # "LOW" | "MEDIUM" | "HIGH"
    hallucination_blocked: bool
    audit_notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "abstained": self.abstained,
            "evidence_confidence": round(float(self.evidence_confidence), 4),
            "contrastive_margin": round(float(self.contrastive_margin), 4),
            "grounding_ratio": round(float(self.grounding_ratio), 4),
            "risk_level": self.risk_level,
            "hallucination_blocked": self.hallucination_blocked,
            "audit_notes": self.audit_notes,
        }


class LLMReasonerAndHallucinationGuard:
    """Supports three switchable LLM modes plus deterministic evidence grounding verification."""

    def __init__(
        self,
        local_model_name: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        api_model: str | None = None,
    ) -> None:
        self.local_model_name = local_model_name or os.getenv(
            "LOCAL_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"
        )
        self.api_base = api_base or os.getenv("LLM_API_BASE", "https://api.openai.com/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.api_model = api_model or os.getenv("LLM_MODEL", "gpt-4o-mini")

        self._local_tokenizer = None
        self._local_model = None
        self._local_load_error: str | None = None

    def _ensure_local_llm(self) -> bool:
        if self._local_model is not None:
            return True
        if self._local_load_error is not None:
            return False
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self._local_tokenizer = AutoTokenizer.from_pretrained(self.local_model_name)
            self._local_model = AutoModelForCausalLM.from_pretrained(
                self.local_model_name,
                dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self._local_model.eval()
            return True
        except Exception as exc:
            self._local_load_error = str(exc)
            return False

    def evaluate_evidence_and_guard(
        self,
        paths: list[ReasoningPath],
        contrastive_margin: float,
        theta_abstain: float,
        use_hallucination_guard: bool,
        linked_entity_score: float,
    ) -> HallucinationAudit:
        """Assess evidence support & decide whether to safely abstain from answering."""
        if not paths:
            return HallucinationAudit(
                abstained=use_hallucination_guard,
                evidence_confidence=0.0,
                contrastive_margin=0.0,
                grounding_ratio=0.0,
                risk_level="HIGH",
                hallucination_blocked=use_hallucination_guard,
                audit_notes=["知识图谱中未检索到连通的推理证据路径，判定为高幻觉风险。"],
            )

        top_path = paths[0]
        # Composite evidence confidence blends contrastive validity probability,
        # full-path semantic alignment, entity linking reliability, and contrastive margin
        con_component = (
            top_path.contrastive_score
            if top_path.contrastive_score > 0
            else max(0.0, top_path.semantic_score)
        )
        sem_component = max(0.0, min(1.0, top_path.semantic_score))
        evidence_conf = (
            0.46 * max(0.0, min(1.0, con_component))
            + 0.30 * sem_component
            + 0.14 * max(0.0, min(1.0, top_path.final_score))
            + 0.06 * max(0.0, min(1.0, linked_entity_score))
            + 0.04 * min(1.0, contrastive_margin * 2.5)
        )
        evidence_conf = max(0.0, min(1.0, evidence_conf))

        notes: list[str] = []
        abstained = False
        hallucination_blocked = False

        if evidence_conf < theta_abstain:
            risk_level = "HIGH"
            notes.append(
                f"证据置信度 ({evidence_conf:.3f}) 低于自适应拒答阈值 ({theta_abstain:.3f})。"
            )
            if use_hallucination_guard:
                abstained = True
                hallucination_blocked = True
                notes.append("幻觉抑制门控已触发：拒绝生成无图谱支撑的猜测性回答。")
            else:
                notes.append("当前处于未启用幻觉抑制的消融模式，系统将强制输出低置信度猜测。")
        elif evidence_conf < theta_abstain + 0.14 or contrastive_margin < 0.04:
            risk_level = "MEDIUM"
            notes.append("已找到候选路径，但次优干扰路径得分接近，建议结合证据链人工复核。")
        else:
            risk_level = "LOW"
            notes.append("高置信度多跳证据链通过对比式重排与实体一致性校验。")

        return HallucinationAudit(
            abstained=abstained,
            evidence_confidence=evidence_conf,
            contrastive_margin=contrastive_margin,
            grounding_ratio=1.0 if not abstained else 0.0,
            risk_level=risk_level,
            hallucination_blocked=hallucination_blocked,
            audit_notes=notes,
        )

    def _build_evidence_prompt(
        self,
        question: str,
        paths: list[ReasoningPath],
        language: str = "zh",
    ) -> list[dict[str, str]]:
        evidence_lines = [
            f"{i + 1}. {p.to_text()} (综合得分: {p.final_score:.3f})"
            for i, p in enumerate(paths[:5])
        ]
        ev_block = "\n".join(evidence_lines) if evidence_lines else "(无可用图谱证据)"
        if language == "zh":
            sys_prompt = (
                "你是一个严格基于知识图谱证据链进行推理的AI助手。"
                "你只能依据下方给出的多跳知识图谱证据链作答，禁止编造未出现在证据链中的事实。"
                "请先直接给出核心答案实体，再用1-2句话说明推理路径。"
            )
            user_prompt = f"问题：{question}\n\n已验证的知识图谱多跳证据链：\n{ev_block}\n\n请基于上述证据给出忠实回答："
        else:
            sys_prompt = (
                "You are a strictly evidence-grounded knowledge graph reasoning assistant. "
                "Answer ONLY using the verified multi-hop KG paths below. Do not invent facts. "
                "State the answer entity concisely and briefly cite the reasoning path."
            )
            user_prompt = f"Question: {question}\n\nVerified KG Reasoning Paths:\n{ev_block}\n\nGrounded Answer:"
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _verify_generated_grounding(
        self,
        text: str,
        paths: list[ReasoningPath],
    ) -> float:
        """Check fraction of evidence entities reflected in generated answer."""
        if not paths or not text:
            return 0.0
        allowed_entities = set()
        for p in paths[:5]:
            allowed_entities.add(p.start_entity)
            allowed_entities.add(p.end_entity)
            for e in p.edges:
                allowed_entities.add(e.head)
                allowed_entities.add(e.tail)
        hits = sum(1 for ent in allowed_entities if ent.lower() in text.lower())
        return min(1.0, hits / max(1, min(len(allowed_entities), 3)))

    def generate_answer(
        self,
        question: str,
        paths: list[ReasoningPath],
        audit: HallucinationAudit,
        language: str = "zh",
        llm_mode: str = "grounded_symbolic",
        api_override: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Generate final response using selected backend while enforcing hallucination guard."""
        # Collect top predicted answer entities (deduplicated)
        candidate_answers: list[str] = []
        for p in paths:
            if p.end_entity not in candidate_answers:
                candidate_answers.append(p.end_entity)
            if len(candidate_answers) >= 5:
                break

        if audit.abstained:
            msg = (
                "【幻觉风险拦截 · 安全拒答】当前知识图谱中未检索到足够高置信度的多跳证据链支持该问题，系统已主动拦截可能的幻觉生成。请核查实体名称或补充图谱知识。"
                if language == "zh"
                else "[Hallucination Guard Triggered — Safe Abstention] Insufficient verified multi-hop KG evidence to answer this query faithfully. Unsupported generation was blocked."
            )
            return {
                "answer_entities": [],
                "answer_text": msg,
                "backend_used": f"{llm_mode} (abstained)",
                "grounding_ratio": 1.0,
            }

        top_answer = candidate_answers[0] if candidate_answers else ""
        top_path_str = paths[0].to_text() if paths else ""

        # Mode 1: OpenAI-compatible API
        if llm_mode == "openai_api":
            cfg = api_override or {}
            base = cfg.get("api_base") or self.api_base
            key = cfg.get("api_key") or self.api_key
            model = cfg.get("api_model") or self.api_model
            if key:
                try:
                    from openai import OpenAI

                    client = OpenAI(api_key=key, base_url=base, timeout=25.0)
                    messages = self._build_evidence_prompt(question, paths, language)
                    resp = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0.1,
                        max_tokens=220,
                    )
                    gen_text = (resp.choices[0].message.content or "").strip()
                    g_ratio = self._verify_generated_grounding(gen_text, paths)
                    audit.grounding_ratio = g_ratio
                    if g_ratio < 0.34 and top_answer:
                        audit.audit_notes.append(
                            "检测到外部LLM回答与图谱主证据对齐偏低，已附加图谱核心结论锚定。"
                        )
                        gen_text += f"\n\n[图谱锚定结论]: {top_answer}（路径：{top_path_str}）"
                    return {
                        "answer_entities": candidate_answers,
                        "answer_text": gen_text,
                        "backend_used": f"openai_api:{model}",
                        "grounding_ratio": g_ratio,
                    }
                except Exception as exc:
                    audit.audit_notes.append(
                        f"外部 LLM API 调用失败 ({type(exc).__name__})，已自动降级为本地证据锚定推理。"
                    )
            else:
                audit.audit_notes.append("未配置 API Key，已自动降级为本地证据锚定推理。")

        # Mode 2: Local PyTorch HuggingFace LLM (Qwen2.5 on RTX 4060)
        if llm_mode == "local_llm":
            if self._ensure_local_llm():
                try:
                    messages = self._build_evidence_prompt(question, paths, language)
                    prompt = self._local_tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = self._local_tokenizer(prompt, return_tensors="pt").to(
                        self._local_model.device
                    )
                    with torch.no_grad():
                        out_ids = self._local_model.generate(
                            **inputs,
                            max_new_tokens=160,
                            do_sample=False,
                            pad_token_id=self._local_tokenizer.eos_token_id,
                        )
                    new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
                    gen_text = self._local_tokenizer.decode(
                        new_tokens, skip_special_tokens=True
                    ).strip()
                    g_ratio = self._verify_generated_grounding(gen_text, paths)
                    audit.grounding_ratio = g_ratio
                    if g_ratio < 0.34 and top_answer:
                        audit.audit_notes.append(
                            "本地LLM输出已由图谱证据锚定校准，防止实体偏移。"
                        )
                        gen_text += f"\n\n[图谱锚定结论]: {top_answer}（路径：{top_path_str}）"
                    return {
                        "answer_entities": candidate_answers,
                        "answer_text": gen_text,
                        "backend_used": f"local_llm:{self.local_model_name}",
                        "grounding_ratio": g_ratio,
                    }
                except Exception as exc:
                    audit.audit_notes.append(
                        f"本地 LLM 生成异常 ({type(exc).__name__})，已降级为符号证据合成器。"
                    )
            else:
                audit.audit_notes.append(
                    f"本地 LLM ({self.local_model_name}) 未就绪，已使用神经符号证据合成器。"
                )

        # Mode 3: Grounded Neuro-Symbolic Synthesis (fast, deterministic, 100% path-faithful)
        if not candidate_answers:
            fallback_txt = (
                "未能检索到有效候选实体。" if language == "zh" else "No candidate entity retrieved."
            )
            return {
                "answer_entities": [],
                "answer_text": fallback_txt,
                "backend_used": "grounded_symbolic",
                "grounding_ratio": 0.0,
            }

        alt_str = "、".join(candidate_answers[1:3]) if len(candidate_answers) > 1 else ""
        if language == "zh":
            text = (
                f"基于已验证的知识图谱多跳推理路径，最可能的答案是：**{top_answer}**。"
                f"\n核心证据链：`{top_path_str}`（{paths[0].hop_count} 跳，综合置信度 {audit.evidence_confidence:.2%}）。"
            )
            if alt_str:
                text += f"\n其余高相关候选实体：{alt_str}。"
        else:
            alt_en = ", ".join(candidate_answers[1:3]) if len(candidate_answers) > 1 else ""
            text = (
                f"Based on verified multi-hop KG reasoning, the top grounded answer is **{top_answer}**."
                f"\nPrimary evidence path: `{top_path_str}` ({paths[0].hop_count}-hop, confidence {audit.evidence_confidence:.2%})."
            )
            if alt_en:
                text += f"\nAdditional supported candidates: {alt_en}."

        audit.grounding_ratio = 1.0
        return {
            "answer_entities": candidate_answers,
            "answer_text": text,
            "backend_used": "grounded_symbolic",
            "grounding_ratio": 1.0,
        }
