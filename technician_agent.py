# technician_agent.py
import os
import time
import json
import psutil
import subprocess
import re
from datetime import datetime
from typing import Optional

from config import BASE_OUTPUT_DIR, DEFAULT_TIMEOUT_SEC
from utils.logger import ensure_dir, safe_print


class TechnicianAgent:
    """
    Technician: executes the experiment code in a fresh venv,
    tracks runtime/memory, logs outputs, and can apply feedback
    by asking the LLM to modify the code.
    """
    def __init__(self, llm):
        self.llm = llm

    # ------------- Import scanner ----------------
    def _extract_imports(self, code: str):
        modules = set()
        for line in code.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("import "):
                parts = line.replace(",", " ").split()
                if len(parts) >= 2:
                    modules.add(parts[1])

            elif line.startswith("from "):
                parts = line.split()
                if len(parts) >= 3:
                    modules.add(parts[1])

        return modules

    def _auto_install_dependencies(self, python_exe: str, code_to_run: str):
        stdlib = {
            "os", "sys", "json", "re", "time", "datetime", "math", "random",
            "subprocess", "pathlib", "itertools", "statistics", "collections",
            "typing", "dataclasses"
        }
        MODULE_TO_PACKAGE = {
            "sklearn": "scikit-learn",
            "sentence_transformers": "sentence-transformers",
            "psutil": "psutil",
            "faiss": "faiss-cpu",
            "faiss_cpu": "faiss-cpu",
        }
        base_packages = set()  # could add common ML libs here if you want

        modules = self._extract_imports(code_to_run)
        pkgs = set()
        for m in modules:
            if m in stdlib or m == "llm_agent":
                continue
            clean_m = m.split()[0].strip()
            pkg = MODULE_TO_PACKAGE.get(clean_m, clean_m.replace("_", "-"))
            pkgs.add(pkg)
        pkgs |= base_packages

        if not pkgs:
            safe_print("[Technician] No external deps detected.")
            return

        safe_print(f"[Technician] Installing packages inside venv: {pkgs}")
        for pkg in pkgs:
            try:
                subprocess.run([python_exe, "-m", "pip", "install", pkg], check=True)
            except subprocess.CalledProcessError as e:
                safe_print(f"[Technician] Failed to install {pkg}: {e}")

    # ------------- Main execution ----------------
    def implement_and_run(self, plan, feedback: Optional[str] = None):
        ensure_dir(BASE_OUTPUT_DIR)
        topic = self._sanitize(plan.question)
        topic_dir = os.path.join(BASE_OUTPUT_DIR, topic)
        ensure_dir(topic_dir)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_path = os.path.join(topic_dir, f"experiment_{ts}")
        ensure_dir(base_path)

        if not getattr(plan, "code_snippet", None):
            safe_print("[Technician] No code_snippet in plan. Nothing to run.")
            return {"error": "No code_snippet in plan."}

        script_path = os.path.join(base_path, "generated_experiment.py")
        code_to_run = plan.code_snippet

        if feedback:
            prompt = f"""
You are the TECHNICIAN LLM.

Improve the following Python experiment code based on this feedback:
{feedback}

Return ONLY updated Python code (no explanation, no backticks).

--- CODE START ---
{code_to_run}
--- CODE END ---
"""
            improved = self.llm.ask(prompt, role="technician", tag="code_improve")
            code_to_run = improved.strip()

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code_to_run)

        venv_dir = os.path.join(base_path, "venv")
        python_exe = os.path.join(
            venv_dir, "Scripts", "python.exe"
        ) if os.name == "nt" else os.path.join(venv_dir, "bin", "python")

        try:
            subprocess.run(["python", "-m", "venv", venv_dir], check=True)
            subprocess.run([python_exe, "-m", "pip", "install", "--upgrade", "pip"], check=True)

            # Install detected deps
            self._auto_install_dependencies(python_exe, code_to_run)

            # Run in sandbox
            process = psutil.Process()
            mem_before = process.memory_info().rss
            start = time.perf_counter()

            env = os.environ.copy()
            project_root = os.path.dirname(os.path.abspath(__file__))
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = project_root + (os.pathsep + existing_pp if existing_pp else "")

            safe_print(f"[Technician] Running experiment: {script_path}")
            result = subprocess.run(
                [python_exe, script_path],
                capture_output=True,
                text=True,
                timeout=DEFAULT_TIMEOUT_SEC,
                env=env,
            )
            elapsed = time.perf_counter() - start
            mem_after = process.memory_info().rss

            output_log = {
                "execution_time_sec": round(elapsed, 5),
                "memory_used_MB": round((mem_after - mem_before) / 1024**2, 5),
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
                "script_path": script_path,
                "timestamp": ts,
                "question": plan.question,
                "feedback": feedback or "",
                "experiment_dir": base_path,
                "code": code_to_run
            }

            log_path = os.path.join(base_path, "experiment_output_log.json")
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(output_log, f, indent=2)

            safe_print("[Technician] Execution complete, logs saved.")
            plan.code_snippet = code_to_run
            return output_log

        except subprocess.TimeoutExpired:
            safe_print("[Technician] Experiment timed out.")
            return {"error": "timeout"}
        except subprocess.CalledProcessError as e:
            safe_print(f"[Technician] Setup failed: {e}")
            return {"error": f"setup_failed: {e}"}

    def _sanitize(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[<>:\"/\\|?*]", "", text)
        text = re.sub(r"\s+", "_", text)
        return text[:80]
