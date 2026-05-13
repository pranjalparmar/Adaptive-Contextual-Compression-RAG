from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
import numpy as np
from src.config import (
    FAST_REPO, FAST_FILE,
    REASONING_REPO, REASONING_FILE, 
    EMBEDDING_MODEL, CTX_SIZE
)
from src.storage import StorageManager

class ACCRAGEngine:
    def __init__(self):
        self.storage = StorageManager()
        self.embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        self.index = None
        self.doc_ids = []
        self.current_doc = None

        # 1. Load FAST Model (Selector)
        print("🚀 Loading Selector (Qwen 1.5B)...")
        path_fast = hf_hub_download(repo_id=FAST_REPO, filename=FAST_FILE)
        self.fast_llm = Llama(
            model_path=path_fast,
            n_gpu_layers=-1,
            n_ctx=CTX_SIZE,
            verbose=False
        )

        # 2. Load HEAVY Model (Reasoning)
        print("🧠 Loading Brain (Mistral 7B)...")
        path_heavy = hf_hub_download(repo_id=REASONING_REPO, filename=REASONING_FILE)
        self.brain_llm = Llama(
            model_path=path_heavy,
            n_gpu_layers=-1,
            n_ctx=CTX_SIZE,
            verbose=False
        )

    def load_document(self, filename):
        self.index, self.doc_ids = self.storage.load_faiss(filename)
        self.current_doc = filename
        return True if self.index else False

    def query(self, user_query):
        logs = []
        if not self.index:
            return "Load a document first.", logs, "None", "None"

        # 1. Retrieval
        q_emb = self.embedder.encode([user_query])
        D, I = self.index.search(q_emb, k=3)
        
        candidates = []
        for idx in I[0]:
            if idx != -1:
                db_id = self.doc_ids[idx]
                candidates.append(self.storage.get_chunk(db_id))

        if not candidates:
            return "No info found.", logs, "None", "None"

        best_context = None
        best_level = "None"
        found = False

        # 2. Adaptive Selection (Using FAST Model)
        # We define levels: 0=Summary(G1), 1=Bullets(G2), 2=Full(G3)
        
        # Pass 1: Check Summaries (Fastest)
        for i, (g1, g2, g3, src) in enumerate(candidates):
            logs.append(f"⚡ Qwen checking Candidate {i+1} Summary...")
            if self._is_sufficient(user_query, g1):
                best_context = g1
                best_level = f"Doc {i+1} (Summary)"
                found = True
                break
        
        # Pass 2: Check Bullets
        if not found:
            for i, (g1, g2, g3, src) in enumerate(candidates):
                logs.append(f"⚡ Qwen checking Candidate {i+1} Bullets...")
                if self._is_sufficient(user_query, g2):
                    best_context = g2
                    best_level = f"Doc {i+1} (Bullets)"
                    found = True
                    break
        
        # Pass 3: Check Full Text (Deep Search)
        if not found:
            for i, (g1, g2, g3, src) in enumerate(candidates):
                logs.append(f"⚡ Qwen checking Candidate {i+1} Full Text...")
                if self._is_sufficient(user_query, g3):
                    best_context = g3
                    best_level = f"Doc {i+1} (Full Text)"
                    found = True
                    break

        # Fallback
        if not found:
            logs.append("⚠️ Selector failed. Using Top-1 Full Text.")
            best_context = candidates[0][2] # G3 of top candidate
            best_level = "Fallback (Top-1 G3)"

        # 3. Final Reasoning (Using BRAIN Model)
        logs.append(f"🧠 Mistral generating answer using: {best_level}")
        
        prompt = f"[INST] Context: {best_context}\n\nQuestion: {user_query}\n\nAnswer: [/INST]"
        output = self.brain_llm(prompt, max_tokens=512, temperature=0.2)
        response = output['choices'][0]['text'].strip()

        return response, logs, best_level, best_context

    def _is_sufficient(self, query, context):
        # Uses Qwen 1.5B
        prompt = f"<|im_start|>user\nDoes this text answer '{query}'? Reply YES or NO.\nText: {context}<|im_end|>\n<|im_start|>assistant\n"
        res = self.fast_llm(prompt, max_tokens=5, temperature=0.0)
        return "YES" in res['choices'][0]['text'].strip().upper()
