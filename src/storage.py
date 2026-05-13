import sqlite3
import pickle
import faiss
import numpy as np
import os
from src.config import DB_PATH, INDEX_PATH

class StorageManager:
    def __init__(self):
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self._init_db()
        self.index = None
        self.doc_ids = [] 

    def _init_db(self):
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_doc TEXT,
                g3_full_text TEXT,
                g2_bullets TEXT,
                g1_summary TEXT
            )
        ''')
        self.conn.commit()

    def get_available_documents(self):
        """Returns filenames that have BOTH SQL entries AND a FAISS index"""
        self.cursor.execute("SELECT DISTINCT source_doc FROM chunks")
        sql_docs = [row[0] for row in self.cursor.fetchall()]
        
        valid_docs = []
        for doc in sql_docs:
            if os.path.exists(os.path.join(INDEX_PATH, f"{doc}.faiss")):
                valid_docs.append(doc)
        return valid_docs

    def get_chunk_count(self, filename):
        """Counts how many chunks of this file are already saved"""
        self.cursor.execute("SELECT COUNT(*) FROM chunks WHERE source_doc=?", (filename,))
        result = self.cursor.fetchone()
        return result[0] if result else 0

    def delete_document(self, filename):
        """Removes a document from DB and deletes its index files"""
        self.cursor.execute("DELETE FROM chunks WHERE source_doc=?", (filename,))
        self.conn.commit()
        
        faiss_path = os.path.join(INDEX_PATH, f"{filename}.faiss")
        pkl_path = os.path.join(INDEX_PATH, f"{filename}.pkl")
        
        if os.path.exists(faiss_path): os.remove(faiss_path)
        if os.path.exists(pkl_path): os.remove(pkl_path)
        print(f"🗑️ Deleted {filename}")

    def save_chunk(self, source, g3, g2, g1):
        self.cursor.execute(
            "INSERT INTO chunks (source_doc, g3_full_text, g2_bullets, g1_summary) VALUES (?, ?, ?, ?)",
            (source, g3, g2, g1)
        )
        self.conn.commit()
        return self.cursor.lastrowid

    def get_chunk(self, chunk_id):
        self.cursor.execute("SELECT g1_summary, g2_bullets, g3_full_text, source_doc FROM chunks WHERE id=?", (chunk_id,))
        return self.cursor.fetchone()

    def append_to_faiss(self, embeddings, id_list, filename):
        """Loads existing index, adds new vectors, and saves immediately"""
        faiss_path = os.path.join(INDEX_PATH, f"{filename}.faiss")
        pkl_path = os.path.join(INDEX_PATH, f"{filename}.pkl")
        
        # Load or Create
        if os.path.exists(faiss_path):
            index = faiss.read_index(faiss_path)
            with open(pkl_path, "rb") as f:
                existing_ids = pickle.load(f)
        else:
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatL2(dimension)
            existing_ids = []

        # Add Data
        index.add(embeddings.astype('float32'))
        existing_ids.extend(id_list)
        
        # Save
        faiss.write_index(index, faiss_path)
        with open(pkl_path, "wb") as f:
            pickle.dump(existing_ids, f)

    def load_faiss(self, filename):
        faiss_path = os.path.join(INDEX_PATH, f"{filename}.faiss")
        pkl_path = os.path.join(INDEX_PATH, f"{filename}.pkl")
        
        if not os.path.exists(faiss_path): return None, []
        
        self.index = faiss.read_index(faiss_path)
        with open(pkl_path, "rb") as f:
            self.doc_ids = pickle.load(f)
        return self.index, self.doc_ids