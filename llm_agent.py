# llm_agent.py
import os
from datetime import datetime
from typing import Optional
import google.generativeai as genai

from config import GEMINI_API_KEY, LLM_ROLE_MODELS, LLM_LOG_DIR
from utils.logger import ensure_dir

class LLMAgent:
    """
    Multi-role LLM router.
    Different roles → different model configs.
    """
    def __init__(self):
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY not set. Please export it in your environment."
            )
        genai.configure(api_key=GEMINI_API_KEY)
        self._models_cache = {}
        ensure_dir(LLM_LOG_DIR)

    def _get_model(self, role: str):
        role = role or "generic"
        model_name = LLM_ROLE_MODELS.get(role, LLM_ROLE_MODELS["generic"])
        if model_name not in self._models_cache:
            self._models_cache[model_name] = genai.GenerativeModel(model_name)
        return self._models_cache[model_name]

    def ask(self, prompt: str, role: str = "generic", tag: str = "generic") -> str:
        """
        Sends a prompt to the appropriate role-model and logs the interaction.
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(LLM_LOG_DIR, f"{tag}_{role}_{ts}.txt")
        model = self._get_model(role)

        try:
            response = model.generate_content(prompt)
            text = (response.text or "").strip()
        except Exception as e:
            text = f"<LLM Error: {e}>"

        with open(log_path, "w", encoding="utf-8") as f:
            f.write("=== ROLE ===\n")
            f.write(f"{role}\n\n")
            f.write("=== PROMPT ===\n")
            f.write(prompt + "\n\n")
            f.write("=== RESPONSE ===\n")
            f.write(text)

        return text or "<empty>"
