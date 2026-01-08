# retrieval_agent.py
import os
from typing import List
from config import KNOWLEDGE_BASE_DIR
from utils.logger import ensure_dir

class RetrievalAgent:
    """
    Very simple retrieval: loads .txt files from knowledge_base/
    and returns top-k files whose names contain a keyword.
    You can later extend this with embeddings, etc.
    """
    def __init__(self):
        ensure_dir(KNOWLEDGE_BASE_DIR)

    def retrieve(self, query: str, k: int = 3) -> List[str]:
        if not os.path.exists(KNOWLEDGE_BASE_DIR):
            return []
        hits = []
        for fname in os.listdir(KNOWLEDGE_BASE_DIR):
            if not fname.endswith(".txt"):
                continue
            if query.lower().split()[0] in fname.lower():
                hits.append(os.path.join(KNOWLEDGE_BASE_DIR, fname))
        hits = hits[:k]
        contents = []
        for h in hits:
            try:
                with open(h, "r", encoding="utf-8") as f:
                    contents.append(f"== {os.path.basename(h)} ==\n" + f.read())
            except:
                continue
        return contents
