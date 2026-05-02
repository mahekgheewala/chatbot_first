import json
import logging
import pickle
import os
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def build_index():
    # Paths
    chunks_input = Path("data/chunks/chunks4.json")
    output_dir = Path("data/faiss_index")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not chunks_input.exists():
        logger.error(f"Input file not found: {chunks_input}")
        return

    # Load data
    logger.info(f"Loading chunks from {chunks_input}...")
    with open(chunks_input, 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    
    chunk_ids = list(chunks_data.keys())
    texts = [chunks_data[cid]['text'] for cid in chunk_ids]
    logger.info(f"Loaded {len(texts)} chunks.")

    # Generate embeddings
    model_name = "all-MiniLM-L6-v2"
    logger.info(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    logger.info("Generating embeddings (this may take a minute)...")
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    embeddings = embeddings.astype(np.float32)
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    logger.info(f"Creating FAISS index (dimension={dimension})...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    # Save files
    # 1. The .index file (vectors)
    index_path = output_dir / "chunks4.index"
    faiss.write_index(index, str(index_path))
    
    # 2. Metadata: chunk_id to actual chunk content
    metadata_path = output_dir / "chunks4_id_to_chunk.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        # We save the data as is - it's already a mapping of id -> chunk
        json.dump(chunks_data, f, indent=2)
        
    # 3. Mapping: index position to chunk_id
    id_mapping = {i: chunk_id for i, chunk_id in enumerate(chunk_ids)}
    id_mapping_path = output_dir / "chunks4_id_to_index.pkl"
    with open(id_mapping_path, 'wb') as f:
        pickle.dump(id_mapping, f)

    logger.info("=" * 50)
    logger.info("INDEX BUILDING COMPLETE")
    logger.info(f"  Index: {index_path}")
    logger.info(f"  Metadata: {metadata_path}")
    logger.info(f"  ID Mapping: {id_mapping_path}")
    logger.info("=" * 50)

if __name__ == "__main__":
    build_index()
