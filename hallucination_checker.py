# hallucination_checker.py
from typing import Dict, Any, Optional
from utils.logger import safe_print

class HallucinationChecker:
    """
    Uses the EVALUATOR + CRITIC LLM roles to estimate hallucination risk.
    This is *researchy* and can be part of your novelty:
    cross-LLM self-consistency & critique.
    """
    def __init__(self, llm):
        self.llm = llm

    def evaluate(self, question: str, answer: str, context_snippet: str = "") -> Dict[str, Any]:
        """
        Returns a dict with several scores:
        - self_consistency: LLM re-evaluates its own answer
        - critic_agreement: separate CRITIC model reviews answer
        - risk_score: combined heuristic
        """
        # Self-consistency check
        eval_prompt = f"""
You are an EVALUATOR.

Question:
{question}

Answer:
{answer}

(Optional context):
{context_snippet}

1. Rate how factually consistent and well-grounded the answer is on a scale 0-1.
2. Briefly justify your rating.

Respond in JSON:
{{
  "self_consistency": float (0-1),
  "justification": "..."
}}
"""
        resp1 = self.llm.ask(eval_prompt, role="evaluator", tag="halluc_eval")
        self_score, justification = self._parse_score(resp1, key="self_consistency")

        # Critic check
        critic_prompt = f"""
You are a CRITIC model reviewing another model's answer.

Question:
{question}

Answer:
{answer}

Give:
1. A score (0-1) where 0 = very hallucinated, 1 = very accurate and grounded.
2. One paragraph of comments.

Return JSON:
{{
  "critic_agreement": float (0-1),
  "comments": "..."
}}
"""
        resp2 = self.llm.ask(critic_prompt, role="critic", tag="halluc_critic")
        critic_score, critic_comments = self._parse_score(resp2, key="critic_agreement")

        # Combine
        if self_score is None:
            self_score = 0.5
        if critic_score is None:
            critic_score = 0.5
        risk = 1.0 - 0.5 * (self_score + critic_score)  # lower score → higher risk

        report = {
            "self_consistency": self_score,
            "justification": justification,
            "critic_agreement": critic_score,
            "critic_comments": critic_comments,
            "risk_score": risk,
            "comments": f"Self: {justification} | Critic: {critic_comments}"
        }
        safe_print("[HallucinationChecker] Report:", report)
        return report

    def _parse_score(self, text: str, key: str):
        import json, ast
        text = text.strip()
        try:
            data = json.loads(text)
        except Exception:
            try:
                data = ast.literal_eval(text)
            except Exception:
                return None, text
        score = data.get(key, None)
        if isinstance(score, (float, int)):
            return float(score), data.get("justification") or data.get("comments", "")
        return None, text
