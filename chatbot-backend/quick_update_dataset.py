"""
QUICK DATASET UPDATE - Simplified Version
Uses existing FAISSSearchEngine embedding model to avoid import conflicts
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import numpy as np

from scraper import Scraper
from enhanced_chunker import EnhancedChunker
from faiss_search_engine import FAISSSearchEngine

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class QuickDatasetManager:
    """Fast dataset update using existing FAISS components"""
    
    def __init__(self):
        self.scraper = Scraper()
        self.chunker = EnhancedChunker()
        self.search_engine = FAISSSearchEngine()
        self.data_dir = Path("data/scraped")
        self.data_dir.mkdir(exist_ok=True, parents=True)
        
    def load_csu_pages(self) -> List[Dict]:
        """Load CSU website pages from existing complete_website_dump.json"""
        logger.info("="*70)
        logger.info("LOADING CYBERSECURITY UMBRELLA WEBSITE DATA")
        logger.info("="*70)
        
        pages = []
        try:
            dump_file = self.data_dir / "complete_website_dump.json"
            if dump_file.exists():
                logger.info(f"Loading from {dump_file}")
                with open(dump_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    pages = data.get('pages', [])
                    logger.info(f"[OK] Loaded {len(pages)} pages")
            else:
                logger.error(f"[ERROR] {dump_file} not found")
        
        except Exception as e:
            logger.error(f"[ERROR] Loading error: {e}")
        
        return pages
    
    def create_chunks(self, pages: List[Dict]) -> List[Dict]:
        """Create optimized chunks from pages"""
        logger.info("\n" + "="*70)
        logger.info("CREATING OPTIMIZED CHUNKS")
        logger.info("="*70)
        
        try:
            # Use enhanced chunker to process all pages
            self.chunker.process_pages(pages)
            
            # Get chunks from chunker
            chunks = self.chunker.chunks
            logger.info(f"[OK] Created {len(chunks)} chunks from {len(pages)} pages")
            logger.info(f"  Total tokens: {self.chunker.stats.get('total_tokens', 0)}")
            logger.info(f"  Avg tokens per chunk: {self.chunker.stats.get('avg_tokens_per_chunk', 0):.0f}")
            
            # Save chunks using chunker's method
            self.chunker.save_chunks(str(self.data_dir / "chunks.json"))
            logger.info(f"[OK] Saved chunks to chunks.json")
            
        except Exception as e:
            logger.error(f"[ERROR] Chunking error: {e}")
            import traceback
            traceback.print_exc()
            chunks = []
        
        return chunks
    
    def generate_embeddings(self, chunks: List[Dict]) -> Dict:
        """Generate embeddings using FAISS model"""
        logger.info("\n" + "="*70)
        logger.info("GENERATING EMBEDDINGS")
        logger.info("="*70)
        
        # Load the embedding model from FAISS engine
        logger.info("Loading embedding model...")
        try:
            # We need to load the model - FAISS search engine will do this
            self.search_engine.embedding_model = __import__('sentence_transformers').SentenceTransformer('all-MiniLM-L6-v2')
            logger.info(f"[OK] Model loaded (dimension: {self.search_engine.embedding_dimension})")
        except Exception as e:
            logger.error(f"[ERROR] Failed to load embedding model: {e}")
            logger.error("This typically means sentence-transformers or torch has issues")
            return None
        
        # Generate embeddings
        embeddings_data = {'chunks': []}
        try:
            for idx, chunk in enumerate(chunks):
                text = chunk.get('text', '')
                if not text:
                    continue
                
                # Generate embedding
                embedding = self.search_engine.embedding_model.encode(
                    text,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                ).astype(np.float32).tolist()
                
                chunk['embedding'] = embedding
                embeddings_data['chunks'].append(chunk)
                
                if (idx + 1) % 50 == 0:
                    logger.info(f"  Generated {idx + 1}/{len(chunks)} embeddings")
            
            logger.info(f"[OK] Generated {len(embeddings_data['chunks'])} embeddings")
            
            # Save embeddings
            embeddings_file = self.data_dir / "embeddings.json"
            with open(embeddings_file, 'w', encoding='utf-8') as f:
                json.dump(embeddings_data, f, indent=2)
            logger.info(f"[OK] Saved embeddings to {embeddings_file}")
            
            return embeddings_data
            
        except Exception as e:
            logger.error(f"[ERROR] Embedding generation error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def build_faiss_index(self, embeddings_data: Dict) -> bool:
        """Build FAISS index from embeddings"""
        logger.info("\n" + "="*70)
        logger.info("BUILDING FAISS INDEX")
        logger.info("="*70)
        
        try:
            import faiss
            
            chunks = embeddings_data.get('chunks', [])
            logger.info(f"Building index from {len(chunks)} embeddings...")
            
            # Extract embeddings as numpy array
            embeddings = []
            for chunk in chunks:
                if 'embedding' in chunk:
                    embeddings.append(np.array(chunk['embedding'], dtype=np.float32))
            
            embeddings = np.array(embeddings, dtype=np.float32)
            logger.info(f"[OK] Extracted {len(embeddings)} embeddings, shape: {embeddings.shape}")
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatL2(dimension)
            index.add(embeddings)
            logger.info(f"[OK] Created FAISS index with {index.ntotal} vectors")
            
            # Save index
            index_path = self.data_dir / "faiss_index.bin"
            faiss.write_index(index, str(index_path))
            logger.info(f"[OK] Saved FAISS index to {index_path}")
            
            # Create mapping
            mapping = {str(idx): f"chunk_{idx:04d}" for idx in range(len(chunks))}
            mapping_path = self.data_dir / "chunk_id_mapping.json"
            with open(mapping_path, 'w', encoding='utf-8') as f:
                json.dump(mapping, f, indent=2)
            logger.info(f"[OK] Created and saved chunk mapping")
            
            return True
            
        except Exception as e:
            logger.error(f"[ERROR] Index building error: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run(self):
        """Execute complete dataset update"""
        logger.info("\n" + "="*70)
        logger.info("STARTING COMPLETE DATASET UPDATE")
        logger.info("="*70)
        
        # Step 1: Load website data
        pages = self.load_csu_pages()
        if not pages:
            logger.error("No pages loaded, stopping")
            return False
        
        # Step 2: Create chunks
        chunks = self.create_chunks(pages)
        if not chunks:
            logger.error("No chunks created, stopping")
            return False
        
        # Step 3: Generate embeddings
        embeddings_data = self.generate_embeddings(chunks)
        if not embeddings_data:
            logger.error("Embedding generation failed, stopping")
            return False
        
        # Step 4: Build index
        if not self.build_faiss_index(embeddings_data):
            logger.error("Index building failed, stopping")
            return False
        
        logger.info("\n" + "="*70)
        logger.info("[OK] DATASET UPDATE COMPLETE!")
        logger.info("="*70)
        logger.info(f"Total chunks: {len(chunks)}")
        logger.info(f"Files updated:")
        logger.info(f"  - data/scraped/chunks.json")
        logger.info(f"  - data/scraped/embeddings.json")
        logger.info(f"  - data/scraped/faiss_index.bin")
        logger.info(f"  - data/scraped/chunk_id_mapping.json")
        logger.info("\nNext: Restart backend to load new index (python main.py)")
        logger.info("="*70)
        
        return True


if __name__ == "__main__":
    manager = QuickDatasetManager()
    success = manager.run()
    exit(0 if success else 1)
