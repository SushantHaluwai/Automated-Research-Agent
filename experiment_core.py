# experiment_core.py
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

@dataclass
class ExperimentPlan:
    question: str
    hypothesis: str
    variables: Dict[str, Any]
    metrics: List[str]
    method_overview: str
    code_snippet: Optional[str] = None
    domain: Optional[str] = None
    conference: Optional[str] = None

@dataclass
class ExperimentResult:
    raw_data: Any
    analysis: str
    figure_path: str = ""
    llm_feedback: str = ""
    architecture_diagram: Optional[str] = None
    run_id: Optional[str] = None
    feedback_prompt: Optional[str] = None
    hallucination_report: Optional[Dict[str, Any]] = None

def validate_experiment_plan(plan: ExperimentPlan) -> bool:
    ok = True
    if not plan.hypothesis:
        print("[Rigor] Missing hypothesis.")
        ok = False
    if not isinstance(plan.variables, dict):
        print("[Rigor] Variables must be dict.")
        ok = False
    if not plan.variables.get("independent") or not plan.variables.get("dependent"):
        print("[Rigor] Plan must have independent and dependent variables.")
        ok = False
    if not plan.metrics:
        print("[Rigor] No metrics defined.")
        ok = False
    print("[Rigor] Plan validation:", "PASSED\n" if ok else "FAILED\n")
    return ok

def validate_execution_results(raw_data: Any) -> bool:
    if raw_data is None:
        print("[Rigor] Execution validation failed: None.")
        return False
    if isinstance(raw_data, dict) and raw_data.get("error"):
        print("[Rigor] Execution validation failed: Error in result.")
        return False
    if isinstance(raw_data, list) and len(raw_data) == 0:
        print("[Rigor] Execution validation failed: Empty list.")
        return False
    print("[Rigor] Execution validation: PASSED.\n")
    return True

def plan_to_dict(plan: ExperimentPlan) -> Dict[str, Any]:
    return asdict(plan)
