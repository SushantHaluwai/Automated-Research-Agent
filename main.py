# main.py
import os
import json
from glob import glob

from llm_agent import LLMAgent
from architect_agent import ArchitectAgent
from technician_agent import TechnicianAgent
from evaluator_agent import EvaluatorAgent
from memory_agent import MemoryAgent
from critique_agent import CritiqueAgent
from paper_writer_agent import PaperWriterAgent
from retrieval_agent import RetrievalAgent
from knowledge_agent import KnowledgeAgent
from arxiv_agent import ArxivAgent
from verification_agent import VerificationAgent

from experiment_core import (
    ExperimentPlan,
    validate_experiment_plan,
    validate_execution_results,
    plan_to_dict,
)
from config import (
    BASE_EXPERIMENT_DIR,
    BASE_OUTPUT_DIR,
    MAX_IMPROVEMENT_ROUNDS,
    PDF_KNOWLEDGE_DIR,
)
from utils.logger import ensure_dir, safe_print


class ResearchAssistant:
    def __init__(self):
        self.llm = LLMAgent()
        self.architect = ArchitectAgent(self.llm)
        self.technician = TechnicianAgent(self.llm)
        self.memory = MemoryAgent()
        self.critic = CritiqueAgent(self.llm)
        self.evaluator = EvaluatorAgent(self.llm, self.architect)
        self.paper_writer = PaperWriterAgent(self.llm, self.architect)

        # New agents
        self.retriever = RetrievalAgent()
        self.knowledge = KnowledgeAgent()
        self.arxiv = ArxivAgent()
        self.verifier = VerificationAgent(self.llm)

        ensure_dir(BASE_EXPERIMENT_DIR)
        ensure_dir(BASE_OUTPUT_DIR)

    def _topic_folder(self, question: str) -> str:
        import re
        t = question.lower().strip()
        t = re.sub(r"[<>:\"/\\|?*]", "", t)
        t = re.sub(r"\s+", "_", t)
        path = os.path.join(BASE_EXPERIMENT_DIR, t[:80])
        ensure_dir(path)
        return path

    def _ingest_local_pdfs(self, question: str):
        """
        Automatically ingest PDFs placed in knowledge_base/pdfs for this topic.
        """
        if not os.path.exists(PDF_KNOWLEDGE_DIR):
            return
        pdfs = glob(os.path.join(PDF_KNOWLEDGE_DIR, "*.pdf"))
        if not pdfs:
            return
        safe_print(f"[Research] Ingesting {len(pdfs)} local PDFs from {PDF_KNOWLEDGE_DIR}...")
        for p in pdfs:
            self.knowledge.ingest_pdf(p, topic=question)

    def _build_research_context(self, question: str) -> str:
        """
        Combine:
        - simple keyword-based retrieval from knowledge_base/*.txt
        - FAISS semantic search over ingested PDF chunks
        """
        snippets = []

        # Keyword-based .txt retrieval
        try:
            txts = self.retriever.retrieve(question, k=3)
            snippets.extend(txts)
        except Exception as e:
            safe_print(f"[ResearchContext] retrieval_agent error: {e}")

        # FAISS semantic retrieval
        try:
            results = self.knowledge.semantic_search(question, k=5)
            for r in results:
                snippets.append(
                    f"[FAISS:{r.get('source_pdf', 'unknown')}] {r.get('text', '')}"
                )
        except Exception as e:
            safe_print(f"[ResearchContext] knowledge_agent error: {e}")

        ctx = "\n\n".join(snippets)
        return ctx[:8000]

    def _load_or_new_plan(
        self,
        question: str,
        domain: str,
        conf: str,
        exp_path: str,
        research_context: str,
    ) -> ExperimentPlan:
        plan_path = os.path.join(exp_path, "experiment_plan.json")
        if os.path.exists(plan_path):
            with open(plan_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            safe_print("[Main] Resuming from existing plan.")
            return ExperimentPlan(**data)
        else:
            safe_print("[Main] Creating new experiment plan via Architect.")
            plan = self.architect.design_experiment(
                question, domain, conf, research_context=research_context
            )
            if validate_experiment_plan(plan):
                with open(plan_path, "w", encoding="utf-8") as f:
                    json.dump(plan_to_dict(plan), f, indent=2)
            return plan

    def _format_log_for_critic(self, raw_data):
        try:
            subset = {
                "execution_time_sec": raw_data.get("execution_time_sec"),
                "memory_used_MB": raw_data.get("memory_used_MB"),
                "stdout": raw_data.get("stdout", "")[:1500],
                "stderr": raw_data.get("stderr", "")[:1500],
                "returncode": raw_data.get("returncode"),
                "script_path": raw_data.get("script_path"),
                "feedback": raw_data.get("feedback"),
            }
            return json.dumps(subset, indent=2)
        except Exception:
            return str(raw_data)[:2000]

    def conduct_experiment(self, question: str):
        exp_path = self._topic_folder(question)

        # Optional: basic topic info
        domain = input("Enter research domain (or blank): ").strip() or None
        conf = input("Enter target conference (or blank): ").strip() or None

        # 0. Ingest local PDFs + arXiv into FAISS
        self._ingest_local_pdfs(question)
        try:
            self.arxiv.search_and_ingest(question, self.knowledge)
        except Exception as e:
            safe_print(f"[Arxiv] Skipping arXiv ingestion due to error: {e}")

        research_context = self._build_research_context(question)

        plan = self._load_or_new_plan(question, domain, conf, exp_path, research_context)
        if not validate_experiment_plan(plan):
            safe_print("[Main] Invalid plan, aborting.")
            return

        # Chain-of-Verification on plan
        verification_report = self.verifier.verify_plan_with_context(plan, research_context)
        safe_print("\n[Plan Verification]\n", verification_report)

        # Load memory
        past = self.memory.load_topic_memory(question)
        if past:
            safe_print("\n[Memory] Past runs summary exists. Using to guide improvements.\n")

        # Initial run
        raw = self.technician.implement_and_run(plan)
        if not validate_execution_results(raw):
            return
        result = self.evaluator.evaluate(plan, raw)
        safe_print("\n[Initial Analysis]\n", result.analysis)

        iterations_log = []
        iterations_log.append({"initial": result.analysis})
        self.memory.append_memory(question, {"type": "initial", "analysis": result.analysis})

        # Improvement loop
        rounds = 0
        while rounds < MAX_IMPROVEMENT_ROUNDS:
            user_choice = input(
                "\nType 'improve' to refine, 'done' to finalize, 'bye' to save & exit: "
            ).strip().lower()
            if user_choice == "done":
                break
            if user_choice == "bye":
                safe_print("[Main] Session saved. You can rerun later.")
                return
            if user_choice != "improve":
                safe_print("[Main] Unknown choice, skipping.")
                continue

            # Critic suggests improvements with full logs
            log_for_critic = self._format_log_for_critic(raw)
            critic_suggestions = self.critic.propose_improvements(
                question, result.analysis, result.hallucination_report, experiment_log=log_for_critic
            )
            safe_print("\n[Critic Suggestions]\n", critic_suggestions)

            custom_fb = input(
                "\nEnter your own improvement feedback (or press Enter to use Critic suggestions): "
            ).strip()
            feedback = custom_fb if custom_fb else critic_suggestions

            raw_improved = self.technician.implement_and_run(plan, feedback=feedback)
            if not validate_execution_results(raw_improved):
                safe_print("[Main] Improved execution failed.")
                break

            result = self.evaluator.evaluate(plan, raw_improved)
            safe_print("\n[Improved Analysis]\n", result.analysis)

            rounds += 1
            iterations_log.append({f"improvement_{rounds}": result.analysis})
            self.memory.append_memory(
                question,
                {
                    "type": f"improvement_{rounds}",
                    "analysis": result.analysis,
                    "feedback": feedback,
                },
            )
            raw = raw_improved  # for next loop's critic

        # Add past memory into iterations log so writer sees ALL history
        past_mem = self.memory.load_topic_memory(question)
        if past_mem:
            iterations_log.append({"past_memory": json.dumps(past_mem, indent=2)})

        # Build iterations markdown
        iter_md_parts = []
        for item in iterations_log:
            for key, val in item.items():
                iter_md_parts.append(f"### {key}\n{val}\n")
        iterations_md = "\n".join(iter_md_parts)

        # Final discussion
        disc_prompt = f"""
You are the WRITER.

Summarize and discuss the final state of this experiment.

Question: {question}
Plan hypothesis: {plan.hypothesis}
Method: {plan.method_overview}
Final analysis: {result.analysis}
Hallucination report: {result.hallucination_report}

Write a 2–3 paragraph Discussion section, including limitations and future work.
"""
        discussion_text = self.llm.ask(disc_prompt, role="writer", tag="discussion")

        # Extra context for the paper
        extra_context = research_context
        if past_mem:
            extra_context += "\n\n[Topic memory across runs]\n" + json.dumps(past_mem, indent=2)

        # Use paper writer agent
        paper_md = self.paper_writer.write_paper(
            plan, result, iterations_md, extra_context=extra_context
        )
        paper_path = os.path.join(exp_path, "research_paper.md")
        with open(paper_path, "w", encoding="utf-8") as f:
            f.write(paper_md)

        safe_print(f"\n[✓] Paper saved to: {paper_path}")

        # Chain-of-Verification on paper draft
        verification_notes = self.verifier.verify_paper(paper_md, research_context)
        notes_path = os.path.join(exp_path, "paper_verification_notes.md")
        with open(notes_path, "w", encoding="utf-8") as f:
            f.write(verification_notes)
        safe_print(f"[✓] Paper verification notes saved to: {notes_path}")

        return paper_md


if __name__ == "__main__":
    ra = ResearchAssistant()
    safe_print("Welcome to the Multi-LLM Research Lab Assistant!\n")
    while True:
        q = input("Enter a research experiment question (or 'exit'): ").strip()
        if q.lower() == "exit":
            break
        ra.conduct_experiment(q)
        print("\n---\n")
