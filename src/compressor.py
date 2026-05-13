import os
import gc
import fitz  # PyMuPDF
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
from huggingface_hub import hf_hub_download
import numpy as np

from src.config import (
    DOCS_DIR, FAST_REPO, FAST_FILE, VISION_REPO, VISION_FILE, VISION_CLIP,
    EMBEDDING_MODEL, CTX_SIZE, CHUNK_SIZE, CHUNK_OVERLAP
)
from src.storage import StorageManager

class OfflineProcessor:
    def __init__(self, progress_callback=None):
        self.log = progress_callback if progress_callback else print
        self.storage = StorageManager()
        self.embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

        # --- Load 1.5B Text Model (The Compressor) ---
        self.log("⚙️ Loading Text Worker (Qwen 1.5B)...")
        path_fast = hf_hub_download(repo_id=FAST_REPO, filename=FAST_FILE)
        self.fast_llm = Llama(
            model_path=path_fast,
            n_gpu_layers=-1,
            n_ctx=CTX_SIZE,
            verbose=False
        )

        # --- Load Vision Model (The Eyes) ---
        self.log("👁️ Loading Vision Worker (Qwen VL)...")
        path_vis = hf_hub_download(repo_id=VISION_REPO, filename=VISION_FILE)
        path_clip = hf_hub_download(repo_id=VISION_REPO, filename=VISION_CLIP)
        
        self.vis_handler = Llava15ChatHandler(clip_model_path=path_clip)
        self.vision_llm = Llama(
            model_path=path_vis,
            chat_handler=self.vis_handler,
            n_ctx=4096,
            n_gpu_layers=-1,
            verbose=False
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n## ", "\n\n", "\n", ". ", " "]
        )

    def process_documents(self):
        pdf_files = [f for f in os.listdir(DOCS_DIR) if f.endswith('.pdf')]
        if not pdf_files:
            self.log("❌ No PDFs found.")
            return

        for pdf_file in pdf_files:
            existing = self.storage.get_chunk_count(pdf_file)
            if existing > 0:
                self.log(f"⚠️ {pdf_file} already indexed ({existing} chunks). Skipping.")
                continue

            self.log(f"🆕 Processing {pdf_file}...")
            path = os.path.join(DOCS_DIR, pdf_file)
            
            # 1. EXTRACT CONTENT
            full_text = self._extract_multimodal_content(path)
            
            # 2. CHUNK
            chunks = self.splitter.split_text(full_text)
            self.log(f"   - Split into {len(chunks)} chunks.")

            # 3. COMPRESS & STORE
            batch_emb = []
            batch_ids = []
            
            for i, chunk in enumerate(chunks):
                if i % 5 == 0: self.log(f"   - Compressing {i+1}/{len(chunks)}...")
                
                # Use Fast Model to Compress
                g1, g2 = self._compress_chunk(chunk)
                g3 = chunk
                
                chunk_id = self.storage.save_chunk(pdf_file, g3, g2, g1)
                emb = self.embedder.encode(g3)
                
                batch_emb.append(emb)
                batch_ids.append(chunk_id)

            self.storage.append_to_faiss(np.array(batch_emb), batch_ids, pdf_file)
            self.log(f"✅ {pdf_file} Complete!")
            gc.collect()

    def _extract_multimodal_content(self, pdf_path):
        """Merges Markdown Tables + Text + Vision Descriptions"""
        # Step A: Get Markdown Text (Handles Tables perfectly)
        md_text = pymupdf4llm.to_markdown(pdf_path)
        
        # Step B: Get Vision Descriptions
        doc = fitz.open(pdf_path)
        img_contexts = []
        
        for page_idx, page in enumerate(doc):
            for img_idx, img in enumerate(page.get_images()):
                xref = img[0]
                base = doc.extract_image(xref)
                if len(base["image"]) < 10000: continue # Skip icons
                
                desc = self._describe_image(base["image"])
                img_contexts.append(f"\n\n[DIAGRAM PAGE {page_idx+1}]: {desc}\n")
        
        return md_text + "\n".join(img_contexts)

    def _describe_image(self, img_bytes):
        import base64
        b64 = base64.b64encode(img_bytes).decode('utf-8')
        uri = f"data:image/jpeg;base64,{b64}"
        
        res = self.vision_llm.create_chat_completion(
            messages=[{"role":"user","content":[
                {"type":"text","text":"Transcribe text and describe this diagram strictly."},
                {"type":"image_url","image_url":{"url":uri}}
            ]}],
            max_tokens=256
        )
        return res["choices"][0]["message"]["content"]

    def _compress_chunk(self, text):
        # Uses Qwen 1.5B (Fast)
        safe = text[:3500]
        
        p1 = f"<|im_start|>user\nSummarize this in 1 sentence.\nText: {safe}<|im_end|>\n<|im_start|>assistant\n"
        g1 = self.fast_llm(p1, max_tokens=60, stop=["<|im_end|>"])['choices'][0]['text'].strip()
        
        p2 = f"<|im_start|>user\nExtract 3 key technical facts as bullets.\nText: {safe}<|im_end|>\n<|im_start|>assistant\n"
        g2 = self.fast_llm(p2, max_tokens=120, stop=["<|im_end|>"])['choices'][0]['text'].strip()
        
        return g1, g2
