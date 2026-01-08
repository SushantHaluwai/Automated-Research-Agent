# knowledge_agent.py
import os
import json
from typing import List, Dict, Any

import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from config import KNOWLEDGE_BASE_DIR, VECTOR_STORE_DIR, EMBEDDING_MODEL_NAME
from utils.logger import ensure_dir, safe_print


class KnowledgeAgent:
    """
    Handles:
    - Ingesting PDF papers
    - Chunking them
    - Embedding with sentence-transformers
    - Storing in a FAISS index
    - Semantic search over chunks
    """

    def __init__(self):
        ensure_dir(KNOWLEDGE_BASE_DIR)
        ensure_dir(VECTOR_STORE_DIR)

        self.index_path = os.path.join(VECTOR_STORE_DIR, "faiss_index.bin")
        self.meta_path = os.path.join(VECTOR_STORE_DIR, "faiss_metadata.json")

        safe_print("[KnowledgeAgent] Loading embedding model:", EMBEDDING_MODEL_NAME)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.dim = self.embedder.get_sentence_embedding_dimension()

        self.index = None  # type: ignore
        self.metadata: List[Dict[str, Any]] = []

        self._load_index_and_metadata()

    # ---------------- Internal helpers ----------------

    def _load_index_and_metadata(self):
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            safe_print(f"[KnowledgeAgent] Loaded FAISS index from {self.index_path}")
        else:
            self.index = faiss.IndexFlatL2(self.dim)
            safe_print("[KnowledgeAgent] Created new FAISS index.")

        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            safe_print(f"[KnowledgeAgent] Loaded {len(self.metadata)} metadata entries.")
        else:
            self.metadata = []

    def _save_index_and_metadata(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)
        safe_print("[KnowledgeAgent] Saved FAISS index & metadata.")

    def _pdf_to_text(self, pdf_path: str) -> str:
        reader = PdfReader(pdf_path)
        texts = []
        for page in reader.pages:
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            if txt.strip():
                texts.append(txt)
        return "\n".join(texts)

    def _chunk_text(self, text: str, max_chars: int = 1500) -> List[str]:
        text = text.replace("\r", " ")
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end
        return chunks

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        embeddings = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype("float32")
        return embeddings

    # ---------------- Public API ----------------

    def ingest_pdf(self, pdf_path: str, topic: str):
        """
        Extracts text from a PDF, chunks it, embeds chunks, and appends to FAISS.
        """
        if not os.path.exists(pdf_path):
            safe_print(f"[KnowledgeAgent] PDF not found: {pdf_path}")
            return

        safe_print(f"[KnowledgeAgent] Ingesting PDF: {pdf_path}")
        text = self._pdf_to_text(pdf_path)
        if not text.strip():
            safe_print("[KnowledgeAgent] Empty text after extraction, skipping.")
            return

        chunks = self._chunk_text(text)
        if not chunks:
            safe_print("[KnowledgeAgent] No chunks generated, skipping.")
            return

        embeddings = self._embed_texts(chunks)

        # Add to index
        self.index.add(embeddings)

        # Add to metadata
        for ch in chunks:
            self.metadata.append(
                {
                    "topic": topic,
                    "source_pdf": os.path.basename(pdf_path),
                    "text": ch,
                }
            )

        self._save_index_and_metadata()
        safe_print(f"[KnowledgeAgent] Ingested {len(chunks)} chunks from {pdf_path}")

    def semantic_search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Returns top-k chunks similar to the query.
        """
        if self.index is None or self.index.ntotal == 0:
            safe_print("[KnowledgeAgent] Empty index, no semantic search results.")
            return []

        q_emb = self._embed_texts([query])  # shape: (1, dim)
        D, I = self.index.search(q_emb, k)
        I = I[0]  # indices for this single query

        results = []
        for idx in I:
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[int(idx)]
            results.append(meta)
        return results
