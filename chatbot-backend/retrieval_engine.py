import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from sentence_transformers import SentenceTransformer, CrossEncoder
from contact_hybrid_retriever import ContactHybridRetriever
from contact_query_optimizer import ContactChunkRanker

logger = logging.getLogger(__name__)

class RetrievalEngine:
    """
    Handles all search and ranking logic:
    - Semantic search (Bi-Encoder)
    - Keyword fallback (Fuzzy)
    - Re-ranking (Cross-Encoder)
    """
    
    def __init__(self, embedding_model: SentenceTransformer, reranker_model: CrossEncoder, faiss_index, id_mapping, chunks):
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.faiss_index = faiss_index
        self.id_mapping = id_mapping
        self.chunks = chunks
        
        # SPEED OPTIMIZATION: Pre-calculate reverse mapping {index -> chunk_id}
        # Data structure is { "index": "chunk_id" }
        self.index_to_id = {int(k): str(v) for k, v in id_mapping.items()}
        logger.info(f"[ENGINE] Created reverse index for {len(self.index_to_id)} chunks.")

    def semantic_search(self, query: str, top_k: int = 15) -> List[Dict]:
        """Runs FAISS search and returns metadata chunks."""
        query_embedding = self.embedding_model.encode([query])[0].astype('float32')
        distances, indices = self.faiss_index.search(np.array([query_embedding]), top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1: continue
            
            # O(1) Lookup using reverse mapping
            chunk_id = self.index_to_id.get(int(idx))
            
            if chunk_id and chunk_id in self.chunks:
                chunk = self.chunks[str(chunk_id)].copy()
                chunk['similarity_score'] = float(1.0 / (1.0 + distances[0][i])) # Normalize L2
                results.append(chunk)
                
        return results

    def keyword_search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Simple keyword fallback search."""
        query_words = [w.lower() for w in query.split() if len(w) > 3]
        if not query_words: return []
        
        matches = []
        for cid, chunk in self.chunks.items():
            text = chunk.get('text', '').lower()
            match_count = sum(1 for w in query_words if w in text)
            if match_count > 0:
                chunk_copy = chunk.copy()
                chunk_copy['similarity_score'] = 0.24 # Gray zone score
                chunk_copy['match_type'] = 'keyword'
                matches.append((match_count, chunk_copy))
        
        matches.sort(key=lambda x: x[0], reverse=True)
        return [m[1] for m in matches[:top_k]]

    def rerank(self, query: str, chunks: List[Dict], top_n: int = 5, is_followup: bool = False) -> List[Dict]:
        """
        Cross-Encoder re-ranking with Diversity Penalty for follow-ups.
        Prevents 'Master Overview' chunks from dominating follow-up questions.
        """
        if not chunks or not self.reranker_model:
            return chunks[:top_n]
            
        pairs = [[query, c.get('text', '')] for c in chunks]
        scores = self.reranker_model.predict(pairs)
        
        overview_count = 0
        for i, chunk in enumerate(chunks):
            base_score = float(scores[i])
            chunk_type = chunk.get("chunk_type", "SPECIFIC")
            
            # Apply Diversity Penalty
            if chunk_type == "OVERVIEW":
                if is_followup and overview_count >= 1:
                    # Hard penalty for follow-ups: reduce score by 80% if we already have one overview
                    base_score = base_score * 0.2
                    logger.info(f"[DIVERSITY] Penalizing redundant overview chunk: {chunk.get('chunk_id')}")
                else:
                    overview_count += 1
            
            chunk['rerank_score'] = base_score
            
        ranked = sorted(chunks, key=lambda x: x.get('rerank_score', -99), reverse=True)
        logger.info(f"[RETRIEVAL] Reranked {len(chunks)} down to top {top_n} (followup={is_followup})")
        return ranked[:top_n]
