# architect_agent.py
import json, ast
from typing import Any, Optional, Dict, List
from pydantic import BaseModel, ValidationError

from experiment_core import ExperimentPlan, ExperimentResult
from utils.logger import safe_print


class ExperimentSchema(BaseModel):
    hypothesis: str
    variables: Dict[str, List]
    metrics: List[str]
    method_overview: str
    code_snippet: Optional[str]


class ArchitectAgent:
    def __init__(self, llm):
        self.llm = llm

    def _strip_markdown(self, text: str) -> str:
        if text.strip().startswith("```"):
            lines = [
                ln for ln in text.splitlines()
                if not ln.strip().startswith("```")
            ]
            return "\n".join(lines)
        return text

    def _fix_json_text(self, text: str) -> str:
        text = self._strip_markdown(text)
        text = text.strip()
        text = text.replace("\t", " ")
        return text

    def _parse_schema(self, text: str) -> Optional[ExperimentSchema]:
        cleaned = self._fix_json_text(text)
        try:
            data = json.loads(cleaned)
        except Exception:
            try:
                data = ast.literal_eval(cleaned)
            except Exception:
                return None
        try:
            return ExperimentSchema(**data)
        except ValidationError as e:
            safe_print(f"[Architect] Schema validation error: {e}")
            return None

    def design_experiment(
        self,
        question: str,
        domain: str = None,
        conference: str = None,
        research_context: str = ""
    ) -> ExperimentPlan:
        system_instruction = f"""
You are the ARCHITECT in a multi-LLM research lab.

Goal: Design a SAFE, NOVEL, and EXECUTABLE experiment to explore:
    "{question}"

You MUST:
- Minimize hallucinations.
- Prefer experiments that can be run in Python with standard ML libraries.
- If you assume something, be explicit in the method_overview.
- Ground your design as much as possible in the prior-work context below, without copying text.

You MUST NOT:
- Invent or describe any fictional algorithms (e.g., "NeuroSort").

STRICT IMPLEMENTATION RULES FOR `code_snippet`:
- Do NOT import or call external LLM SDKs (no `openai`, `google.generativeai`, `vertexai`, etc.).
- If LLM calls are needed, ALWAYS use:
      from llm_agent import LLMAgent
      llm = LLMAgent()
      text = llm.ask(prompt_str, role="technician")
- Assume `llm_agent.py` is in the project root.
- Never import google.generativeai or llm_agent inside experiment code.
- Do not write LLM-calling code in experiments.
- All experiments must be self-contained python scripts with no external AI dependencies.
- If the experiment logic needs inference, simulate with math, heuristics, RL, benchmarking, or dataset-driven code.
- Return only runnable python code.
- Prefer pure Python + typical ML libs (numpy, torch, sklearn, sentence-transformers).

Relevant prior-work context (from PDFs / arXiv / notes; may be truncated):
{research_context[:6000]}

Return ONLY a JSON object with the structure:
{{
  "hypothesis": "...",
  "variables": {{
      "independent": [...],
      "dependent": [...],
      "constants": [...]
  }},
  "metrics": [...],
  "method_overview": "...",
  "code_snippet": "..."
}}
"""
        if domain:
            system_instruction += f"\nField/domain: {domain}."
        if conference:
            system_instruction += f"\nTarget conference standard: {conference}."

        prompt = system_instruction
        response = self.llm.ask(prompt, role="architect", tag="experiment_design")
        safe_print("[Architect Raw LLM]:", response[:600], "...\n")

        schema = self._parse_schema(response)
        if schema is None:
            fix_prompt = f"""
The previous JSON you produced was invalid.

Please return ONLY VALID JSON (no extra text) for the same schema and question:
"{question}"
"""
            fix_resp = self.llm.ask(fix_prompt, role="architect", tag="fix_json")
            schema = self._parse_schema(fix_resp)

        if schema is None:
            safe_print("[Architect] Falling back to default simple experiment.")
            return ExperimentPlan(
                question=question,
                hypothesis="Default hypothesis due to JSON parse failure.",
                variables={"independent": ["input_size"], "dependent": ["runtime"], "constants": ["hardware"]},
                metrics=["runtime"],
                method_overview="Compare bubble sort vs Python sorted() for increasing input sizes.",
                code_snippet=None,
                domain=domain,
                conference=conference
            )

        plan = ExperimentPlan(
            question=question,
            hypothesis=schema.hypothesis,
            variables=schema.variables,
            metrics=schema.metrics,
            method_overview=schema.method_overview,
            code_snippet=schema.code_snippet,
            domain=domain,
            conference=conference
        )
        return plan

    def analyze_results(self, plan: ExperimentPlan, raw_data: Any) -> ExperimentResult:
        if isinstance(raw_data, dict) and "stdout" in raw_data:
            summary_lines = [
                f"Execution Time: {raw_data.get('execution_time_sec', '?')} sec",
                f"Memory Used: {raw_data.get('memory_used_MB', '?')} MB",
                f"Return Code: {raw_data.get('returncode', '?')}",
            ]
            if raw_data.get("stdout"):
                summary_lines.append("Output:\n" + raw_data["stdout"].strip())
            if raw_data.get("stderr"):
                summary_lines.append("Errors:\n" + raw_data["stderr"].strip())
            analysis = "\n\n".join(summary_lines)
            return ExperimentResult(raw_data=raw_data, analysis=analysis)
        return ExperimentResult(raw_data=raw_data, analysis="[No valid result format to analyze.]")

    def write_paper(self, plan: ExperimentPlan, result: ExperimentResult, iterations_log: str, discussion_text: str = "") -> str:
        intro_lines = [f"*{plan.question}*"]
        if plan.domain:
            s = f"This research is conducted in the field of {plan.domain}"
            if plan.conference:
                s += f", with an ambition to reach the standards of {plan.conference}."
            else:
                s += "."
            intro_lines.append(s)
        if plan.hypothesis:
            intro_lines.append(f"Hypothesis: {plan.hypothesis}")
        intro_text = "  \n".join(intro_lines)

        if not discussion_text:
            discussion_text = "The results partially support the hypothesis and highlight several open challenges and future directions."

        halluc_section = ""
        if result.hallucination_report:
            hr = result.hallucination_report
            halluc_section = (
                f"**Hallucination Metrics:**  \n"
                f"- Self-Consistency Score: {hr.get('self_consistency', '?'):.3f}  \n"
                f"- Critic Agreement: {hr.get('critic_agreement', '?'):.3f}  \n"
                f"- Overall Hallucination Risk: {hr.get('risk_score', '?'):.3f}  \n"
                f"Comments: {hr.get('comments', '')}\n"
            )

        return f"""
# Research Paper (AutoGenerated)

## Introduction
{intro_text}

## Methodology
{plan.method_overview}  

**Variables:**  
{plan.variables}  

**Metrics:**  
{', '.join(plan.metrics)}

## Experiment Iterations
{iterations_log}

## Results Summary
{result.analysis}

{halluc_section}

## Final LLM Suggestions
{result.llm_feedback}

## Discussion
{discussion_text}
""".strip()
