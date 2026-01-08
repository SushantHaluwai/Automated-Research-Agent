# memory_agent.py
import os
import json
from typing import Dict, Any, List
from utils.logger import ensure_dir, safe_print

class MemoryAgent:
    """
    Simple JSON-based memory of past experiments and improvements.
    Helps reduce repeated mistakes and encourages systematic exploration.
    """
    def __init__(self, base_dir: str = "memory_store"):
        self.base_dir = base_dir
        ensure_dir(self.base_dir)

    def _topic_path(self, topic: str) -> str:
        import re
        topic = topic.lower().strip()
        topic = re.sub(r"[<>:\"/\\|?*]", "", topic)
        topic = re.sub(r"\s+", "_", topic)
        return os.path.join(self.base_dir, topic + ".json")

    def load_topic_memory(self, question: str) -> List[Dict[str, Any]]:
        path = self._topic_path(question)
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def append_memory(self, question: str, entry: Dict[str, Any]):
        path = self._topic_path(question)
        mem = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                mem = json.load(f)
        mem.append(entry)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(mem, f, indent=2)
        safe_print(f"[Memory] Updated memory for topic '{question[:40]}...'")
