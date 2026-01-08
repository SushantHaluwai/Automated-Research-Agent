# verification_agent.py
from experiment_core import ExperimentPlan
from utils.logger import safe_print


class VerificationAgent:
    """
    Chain-of-Verification agent:
    - Verifies experiment plans against retrieved context
    - Verifies paper drafts for consistency and hallucination risk
    """
    def __init__(self, llm):
        self.llm = llm

    def verify_plan_with_context(self, plan: ExperimentPlan, research_context: str) -> str:
        prompt = f"""
You are a VERIFIER in a chain-of-verification loop.

Goals:
1. Check if the proposed experiment is consistent with prior work.
2. Detect obvious logical errors or missing baselines.
3. Suggest concrete fixes.

Research context (from PDFs / arXiv / notes):
{research_context[:6000]}

Proposed plan:
- Question: {plan.question}
- Hypothesis: {plan.hypothesis}
- Method: {plan.method_overview}
- Metrics: {plan.metrics}
- Variables: {plan.variables}

Respond in markdown with sections:
- Checks
- Detected issues
- Suggested fixes
"""
        report = self.llm.ask(prompt, role="evaluator", tag="plan_verification")
        safe_print("[Verifier] Plan verification completed.")
        return report

    def verify_paper(self, draft_md: str, research_context: str = "") -> str:
        prompt = f"""
You are the final VERIFIER.

Task:
1. Read the research paper draft.
2. Check for hallucinations, contradictions, and missing references to the actual experiments.
3. Suggest corrections section-by-section.

If helpful, you may refer to this research context (from PDFs / arXiv / notes):
{research_context[:4000]}

Paper draft (Markdown):
{draft_md}

Respond in markdown with:
- Global assessment
- Section-wise issues
- Concrete revision suggestions
"""
        report = self.llm.ask(prompt, role="evaluator", tag="paper_verification")
        safe_print("[Verifier] Paper verification completed.")
        return report
