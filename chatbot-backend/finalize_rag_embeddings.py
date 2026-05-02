import json
import os
import logging
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def build_final_index():
    """
    Final script to rebuild RAG index from chunk.json
    """
    # Paths
    chunks_input = Path("data/chunks/chunk.json")
    output_dir = Path("data/vector_store")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not chunks_input.exists():
        logger.error(f"Input file not found: {chunks_input}")
        return False

    # 1. Load data
    logger.info(f"Loading chunks from {chunks_input}...")
    with open(chunks_input, 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    
    # In chunk.json, it's a dict of {id: chunk_obj}
    chunk_ids = list(chunks_data.keys())
    # Sort to ensure deterministic index positions
    chunk_ids.sort()
    
    texts = [chunks_data[cid]['text'] for cid in chunk_ids]
    logger.info(f"Loaded {len(texts)} chunks.")

    # 2. Generate embeddings
    model_name = "all-MiniLM-L6-v2"
    logger.info(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    logger.info("Generating embeddings for 516 chunks (this may take a moment)...")
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    embeddings = embeddings.astype(np.float32)
    
    # 3. Create FAISS index
    dimension = embeddings.shape[1]
    logger.info(f"Creating FAISS index (dimension={dimension})...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    # 4. Save results to data/vector_store
    
    # Save the index (.bin)
    index_path = output_dir / "faiss_index.bin"
    faiss.write_index(index, str(index_path))
    logger.info(f"  [OK] Saved FAISS index: {index_path}")
    
    # Save the mapping (JSON) - maps position in index to chunk_id
    # The pipeline expects { "0": "chunk_001", "1": "chunk_002", ... }
    id_mapping = {str(i): chunk_id for i, chunk_id in enumerate(chunk_ids)}
    mapping_path = output_dir / "chunk_id_mapping.json"
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(id_mapping, f, indent=2)
    logger.info(f"  [OK] Saved ID mapping: {mapping_path}")
    
    # Backup existing formatted chunks if any
    formatted_chunks_path = Path("data/chunks/chunks_rag_formatted.json")
    # We'll save a copy of chunk.json as chunks_rag_formatted.json because that's what ProductionRAG looks for
    with open(formatted_chunks_path, 'w', encoding='utf-8') as f:
        # ProductionRAG expects a "chunks" list inside the JSON
        formatted_data = {"chunks": list(chunks_data.values())}
        json.dump(formatted_data, f, indent=2)
    logger.info(f"  [OK] Saved formatted chunks: {formatted_chunks_path}")

    logger.info("=" * 50)
    logger.info("FINAL INDEX REBUILD COMPLETE")
    logger.info(f"  Total Vectors: {index.ntotal}")
    logger.info("=" * 50)
    return True

if __name__ == "__main__":
    success = build_final_index()
    if success:
        print("\nSUCCESS: RAG Knowledge Base has been fully updated.")
    else:
        print("\nFAILED: Embedding generation encountered an error.")
