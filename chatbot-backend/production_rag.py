"""
PRODUCTION RAG SYSTEM (FACADE)
Organized, High-Precision Retrieval-Augmented Generation

This file acts as the primary interface for the RAG system, coordinating:
- Dataset Loading (via DatasetLoader)
- High-Precision Search (via RetrievalEngine)
- Prompt Assembly (via ContextAssembler)
"""

import logging
import hashlib
import time
from typing import List, Dict, Tuple, Optional

from dataset_loader import DatasetLoader
from retrieval_engine import RetrievalEngine
from context_assembler import ContextAssembler
from query_decomposer_v2 import QueryDecomposer
from topic_filter import TopicFilter, QueryTopic
from context_stripper import ContextStripper
from followup_detector import FollowUpDetector
from three_layer_filter import Layer2PostRetrieval, Layer3ResponseFilter
from github_llm_client import get_default_client
from intent_classifier import IntentClassifier, Intent
from query_cache import QueryCache
from query_rewriter import QueryRewriter

logger = logging.getLogger(__name__)

class ProductionRAG:
    def __init__(self,
                 vector_store_dir: str = "data/vector_store",
                 chunks_dir: str = "data/chunks",
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 embedding_dimension: int = 384,
                 retrieval_top_k: int = 15,
                 similarity_threshold: float = 0.20,
                 use_chunks3: bool = False,
                 use_chunks4: bool = False):
        
        self.retrieval_top_k = retrieval_top_k
        self.similarity_threshold = similarity_threshold
        
        # Initialize Core Modules
        # 1. Dataset Loader (I/O)
        self.faiss_index, self.id_mapping, self.chunks = DatasetLoader.load_assets(
            vector_store_dir=vector_store_dir,
            chunks_dir=chunks_dir,
            faiss_index_file="faiss_index.bin",
            chunks_mapping_file="chunk_id_mapping.json",
            use_chunks3=use_chunks3,
            use_chunks4=use_chunks4
        )
        
        # 2. LLM Clients & Models
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.cross_encoder import CrossEncoder
        
        self.embedding_model = SentenceTransformer(embedding_model_name)
        # ms-marco is small (~80MB) but excellent for re-ranking
        self.reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # 3. Intent Classifier (Pre-initialized for performance)
        self.intent_classifier = IntentClassifier(self.embedding_model)
        
        # 4. Retrieval Engine (Brain)
        self.engine = RetrievalEngine(
            self.embedding_model, 
            self.reranker_model,
            self.faiss_index, 
            self.id_mapping, 
            self.chunks
        )
        
        # 5. Missing Features (Phase 2)
        self.cache = QueryCache()

    def answer_query(self, query: str, original_query: Optional[str] = None, _retry: bool = False, intent_type: str = "") -> Dict:
        """Main entry point for answering knowledge queries."""
        start_time = time.time()
        
        # Step 0: Cache Check
        cached_answer = self.cache.get(query)
        if cached_answer and not _retry:
            return {
                "answer": cached_answer,
                "chunks": [],
                "confidence": 1.0,
                "sources": [],
                "from_cache": True,
                "citation_map": {}
            }

        # Step 1: Pre-processing & Decomposition
        is_compound = QueryDecomposer.is_compound(query)
        
        # Step 2: Follow-up Detection
        is_followup, reason = FollowUpDetector.is_followup(query, context_exists=True)

        # Step 3: Retrieval
        raw_chunks = self.engine.semantic_search(query, top_k=self.retrieval_top_k)
        
        # Evaluate Similarity
        max_sim = max([c.get('similarity_score', 0) for c in raw_chunks], default=0)
        if max_sim < 0.25 and max_sim >= 0.15:
            keyword_chunks = self.engine.keyword_search(query, top_k=5)
            raw_chunks.extend(keyword_chunks)
            
        # Step 4: High-Precision Re-ranking
        working_chunks = self.engine.rerank(query, raw_chunks, top_n=5, is_followup=is_followup)
        
        if not working_chunks and max_sim < 0.15:
            return {
                "answer": Layer2PostRetrieval.fallback_response(),
                "chunks": [],
                "confidence": 0.0,
                "sources": [],
                "citation_map": {}
            }

        # Step 5: Prompt Assembly & Generation
        # Only classify if intent_type wasn't passed explicitly
        if not intent_type:
            intent_result = self.intent_classifier.classify(query)
            final_intent_type = intent_result.intent.value
        else:
            final_intent_type = intent_type

        # Map intent to prompt type
        query_type = "factual"
        if final_intent_type == "greeting": query_type = "greeting"
        elif final_intent_type == "contact" or final_intent_type == "static_info": query_type = "contact"
        elif final_intent_type == "bot_identity": query_type = "identity"
        
        system_prompt, citation_map = ContextAssembler.get_system_prompt(working_chunks, query_type=query_type)
        user_prompt = f"User Question: {query}"
        
        try:
            client = get_default_client()
            answer, _ = client.generate(system_prompt, user_prompt, temperature=0.1)
            
            if not answer or answer is None:
                logger.warning("[LLM-WARNING] Empty response from LLM. Network issue or API timeout.")
                answer = "I'm having trouble connecting right now. Please try again in a moment."
                
        except Exception as e:
            logger.error(f"[LLM-ERROR] {e}")
            answer = "I'm having trouble connecting right now. Please try again in a moment."

        # Step 6: Validation & Filtering
        filter_result = Layer3ResponseFilter.apply_filters(
            answer, 
            working_chunks,
            query=query,
            intent_type=final_intent_type
        )
        
        # PHASE 2: Self-Correction Loop integration
        if filter_result.confidence < 0.4 and not _retry and query_type not in ["greeting", "ambiguous"]:
            logger.info(f"[SELF-CORRECT] Low confidence ({filter_result.confidence:.2f}). Attempting rewrite.")
            rewritten_query = QueryRewriter.rewrite(query, filter_result.reasoning)
            
            if rewritten_query != query:
                # Recursive call with retry flag
                retry_result = self.answer_query(rewritten_query, _retry=True)
                
                # Compare and return best result
                if retry_result["confidence"] > filter_result.confidence:
                    logger.info(f"[SELF-CORRECT] Chosen rewritten result (Conf: {retry_result['confidence']:.2f}) over original.")
                    return retry_result
                else:
                    logger.info("[SELF-CORRECT] Original result was better or equal. Keeping it.")

        # PHASE 2: Cache set integration
        # Only cache if confidence is high and it's not a greeting or clarification
        if filter_result.confidence >= 0.5 and query_type not in ["greeting", "ambiguous"]:
            self.cache.set(query, filter_result.answer)

        logger.info(f"[RAG-SUCCESS] Answered in {time.time() - start_time:.2f}s (Confidence: {filter_result.confidence:.2f})")
        
        return {
            "answer": filter_result.answer,
            "chunks": working_chunks,
            "confidence": filter_result.confidence,
            "sources": list(set([c.get("section", "General") for c in working_chunks])),
            "citation_map": citation_map
        }

    def retrieve(self, query, top_k=15):
        return self.engine.semantic_search(query, top_k=top_k)
