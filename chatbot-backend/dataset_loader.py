import os
import json
import faiss
import logging
import pickle
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

class DatasetLoader:
    """
    Handles all I/O operations for the RAG system:
    - Loading FAISS indices
    - Loading chunk mappings
    - Loading document chunks
    """
    
    @staticmethod
    def classify_chunk_type(text: str) -> str:
        """Tag chunks as broad overviews or specific details."""
        overview_signals = [
            "we are", "our mission", "founded in", "company overview", 
            "about us", "leading cybersecurity", "csu is", "official virtual assistant"
        ]
        if any(signal in text.lower() for signal in overview_signals):
            return "OVERVIEW"
        return "SPECIFIC"

    @staticmethod
    def load_assets(
        vector_store_dir: str,
        chunks_dir: str,
        faiss_index_file: str,
        chunks_mapping_file: str,
        use_chunks3: bool = False,
        use_chunks4: bool = False
    ) -> Tuple[faiss.Index, Dict[str, str], Dict[str, Dict]]:
        """
        MANDATORY: Load all runtime assets from disk.
        """
        logger.info("=" * 50)
        logger.info(f"[LOADER] Loading RAG Assets...")
        
        # 1. Load FAISS index
        faiss_index_path = os.path.join(vector_store_dir, faiss_index_file)
        if not os.path.exists(faiss_index_path):
            raise RuntimeError(f"FAISS index not found: {faiss_index_path}")
        
        index = faiss.read_index(faiss_index_path)
        logger.info(f"  [OK] FAISS Index: {index.ntotal} vectors")
        
        # 2. Load chunk ID mapping
        mapping_path = os.path.join(vector_store_dir, chunks_mapping_file)
        if not os.path.exists(mapping_path):
            if use_chunks3 or use_chunks4:
                mapping_path = mapping_path.replace(".json", ".pkl")
            
        id_mapping = {}
        if mapping_path.endswith(".pkl"):
            with open(mapping_path, 'rb') as f:
                mapping_loaded = pickle.load(f)
            id_mapping = { (int(k) if isinstance(k, str) and k.isdigit() else k): v for k, v in mapping_loaded.items() }
        else:
            with open(mapping_path, 'r', encoding='utf-8') as f:
                mapping_loaded = json.load(f)
            id_mapping = { str(k): v for k, v in mapping_loaded.items() }
            
        logger.info(f"  [OK] ID Mapping: {len(id_mapping)} entries")
        
        # 3. Load actual chunks
        chunks_file = "chunk.json"
        if use_chunks3: chunks_file = "chunks3.json"
        if use_chunks4: chunks_file = "chunks4.json"
        
        chunks_path = os.path.join(chunks_dir, chunks_file)
        if not os.path.exists(chunks_path):
             chunks_path = chunks_file
             
        if not os.path.exists(chunks_path):
            raise RuntimeError(f"Chunks file not found: {chunks_path}")
            
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
            
        # [ENHANCEMENT] Tag chunks with types
        for cid, chunk in chunks.items():
            chunk["chunk_type"] = DatasetLoader.classify_chunk_type(chunk.get("text", ""))
            
        logger.info(f"  [OK] Document Chunks: {len(chunks)} items (Categorized)")
        logger.info("=" * 50)
        
        return index, id_mapping, chunks
