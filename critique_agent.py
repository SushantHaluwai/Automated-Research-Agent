# critique_agent.py
from typing import Any
from utils.logger import safe_print


class CritiqueAgent:
    """
    Uses CRITIC role to propose better follow-up experiments
    and highlight flaws in the current design, using full logs.
    """
    def __init__(self, llm):
        self.llm = llm

    def propose_improvements(
        self,
        question: str,
        result_analysis: str,
        hallucination_info: Any,
        experiment_log: Any = None
    ) -> str:
        prompt = f"""
You are a senior research scientist.

Question:
{question}

Current result analysis:
{result_analysis}

Hallucination information:
{hallucination_info}

Experiment execution log (truncated JSON / text):
{experiment_log}

Task:
1. Identify 2-3 key weaknesses or risks in this experiment
   (including anything visible from the stdout/stderr logs).
2. Propose 2-3 concrete follow-up experiments or parameter changes
   that could reduce hallucination and improve rigor.
3. Be specific about *what code changes* or *what hyperparameters*
   should be modified.

Respond in a concise bullet list.
"""
        resp = self.llm.ask(prompt, role="critic", tag="critic_improve")
        safe_print("[Critic] Suggestions generated.")
        return resp
