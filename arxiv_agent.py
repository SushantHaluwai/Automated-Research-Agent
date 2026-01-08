# arxiv_agent.py  – MULTI-PDF UPLOAD VERSION
import os
from typing import List
import arxiv

from config import KNOWLEDGE_BASE_DIR, ARXIV_MAX_RESULTS
from utils.logger import ensure_dir, safe_print


class ArxivAgent:
    """
    Fetches papers from arXiv. If none found → user can upload MULTIPLE PDFs.
    """

    def __init__(self, download_dir: str = None):
        self.download_dir = download_dir or os.path.join(KNOWLEDGE_BASE_DIR, "arxiv_pdfs")
        ensure_dir(self.download_dir)

    def search_and_ingest(self, query: str, knowledge_agent, max_results: int = None) -> List[str]:
        max_results = max_results or ARXIV_MAX_RESULTS
        safe_print(f"\n[ArxivAgent] Searching arXiv for: {query} (max_results={max_results})")

        pdf_paths: List[str] = []

        # ===========================================
        # 🔍 Try arXiv Download First
        # ===========================================
        try:
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )

            for result in search.results():
                try:
                    clean_title = "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in result.title)
                    filename = f"{clean_title[:100].strip().replace(' ', '_')}.pdf"  # limit length to avoid errors
                    pdf_path = os.path.join(self.download_dir, filename)
                    result.download_pdf(filename=pdf_path)
                    pdf_paths.append(pdf_path)
                    knowledge_agent.ingest_pdf(pdf_path, topic=query)
                except Exception as e:
                    safe_print(f"[ArxivAgent] PDF download failed: {e}")

        except Exception as e:
            safe_print(f"[ArxivAgent] arXiv request ERROR: {e}")

        # ===========================================
        # 🟡 FALLBACK — Manual MULTIPLE PDF Upload
        # ===========================================
        if len(pdf_paths) == 0:
            safe_print("\n⚠ No arXiv results / request blocked.")
            safe_print("📄 You can upload MULTIPLE PDFs manually.\n")

            user_input = input(
                "Enter:\n"
                "  • single file → full path\n"
                "  • multiple → comma separated paths\n"
                "  • folder → directory path\n\n"
                "Your input: "
            ).strip()

            # ------------------ folder input ------------------
            if os.path.isdir(user_input):
                for f in os.listdir(user_input):
                    full_path = os.path.join(user_input, f)
                    if full_path.lower().endswith(".pdf"):
                        pdf_paths.append(full_path)
                        knowledge_agent.ingest_pdf(full_path, topic=query)
                safe_print(f"[ArxivAgent] Ingested {len(pdf_paths)} PDFs from folder.")

            # ------------------ multiple comma files ------------------
            elif "," in user_input:
                for path in [x.strip() for x in user_input.split(",")]:
                    if os.path.exists(path) and path.endswith(".pdf"):
                        pdf_paths.append(path)
                        knowledge_agent.ingest_pdf(path, topic=query)

            # ------------------ single file ------------------
            elif os.path.exists(user_input) and user_input.endswith(".pdf"):
                pdf_paths.append(user_input)
                knowledge_agent.ingest_pdf(user_input, topic=query)

            else:
                safe_print("❌ Invalid path(s). No PDF imported.")

        safe_print(f"\n[ArxivAgent] TOTAL PDFs INGESTED = {len(pdf_paths)}\n")
        return pdf_paths
