# evaluator_agent.py
from typing import Any, Dict
from hallucination_checker import HallucinationChecker
from experiment_core import ExperimentPlan, ExperimentResult
from utils.logger import safe_print

class EvaluatorAgent:
    """
    Takes raw results, uses Architect's analysis + HallucinationChecker
    to produce an enriched ExperimentResult.
    """
    def __init__(self, llm, architect):
        self.llm = llm
        self.architect = architect
        self.hchecker = HallucinationChecker(llm)

    def evaluate(self, plan: ExperimentPlan, raw_data: Any) -> ExperimentResult:
        base_result = self.architect.analyze_results(plan, raw_data)

        # Ask LLM to summarize in more "semantic" style (for hallucination eval)
        prompt = f"""
You are summarizing an experiment result for hallucination analysis.

Plan:
Hypothesis: {plan.hypothesis}
Method: {plan.method_overview}
Metrics: {plan.metrics}

Raw Analysis:
{base_result.analysis}

Return a concise summary of the key findings (max 150 words).
"""
        summary = self.llm.ask(prompt, role="evaluator", tag="result_summary")
        base_result.analysis = base_result.analysis + "\n\n[Semantic Summary]\n" + summary

        # Hallucination evaluation
        h_report = self.hchecker.evaluate(plan.question, summary)
        HS = 1 - (self_score + critic_score)/2
        self.hchecker.evaluate(HS)
        base_result.hallucination_report = h_report

        safe_print("[Evaluator] Evaluation complete.")
        return base_result
