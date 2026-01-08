# paper_writer_agent.py
from experiment_core import ExperimentPlan, ExperimentResult
from utils.logger import safe_print


class PaperWriterAgent:
    """
    High-level paper-writing wrapper.
    Delegates section structure to the WRITER LLM role.
    """
    def __init__(self, llm, architect):
        self.llm = llm
        self.architect = architect  # for basic fallback formatter

    def write_paper(
        self,
        plan: ExperimentPlan,
        result: ExperimentResult,
        iterations_log: str,
        extra_context: str = ""
    ) -> str:
        # Ask writer LLM to propose a structured draft
        prompt = f"""
You are the PAPER WRITER in a multi-LLM research lab.

Write a conference-style draft (NeurIPS/ICML style) using Markdown.

Given:
- Question: {plan.question}
- Domain: {plan.domain}
- Target Conference: {plan.conference}
- Hypothesis: {plan.hypothesis}
- Method: {plan.method_overview}
- Metrics: {plan.metrics}
- Iterations log: {iterations_log}
- Final Analysis: {result.analysis}
- Hallucination report: {result.hallucination_report}
- Additional context from PDFs / arXiv / past runs: {extra_context}

Sections to include:
1. Abstract
2. Introduction
3. Related Work (high-level, do NOT fabricate specific paper titles)
4. Methodology
5. Experiments
6. Results & Hallucination Analysis
7. Limitations
8. Conclusion & Future Work

Return ONLY Markdown text (no backticks).
"""
        draft = self.llm.ask(prompt, role="writer", tag="paper_draft")
        if "error" in (draft or "").lower():
            safe_print("[PaperWriter] Error response, using architect fallback.")
            return self.architect.write_paper(plan, result, iterations_log, "")

        safe_print("[PaperWriter] Draft generated.")
        return draft
