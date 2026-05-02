"""
MODULE 3: HYBRID RANKER - TOPIC + VECTOR SIMILARITY

Purpose:
    Combines two retrieval signals into optimal ranking:
    - Topic Relevance (Modules 1-2): keyword/section matching
    - Vector Similarity (FAISS): semantic understanding
    
Benefit:
    Best of both worlds:
    - Topic scoring ensures we answer what user asked about
    - Vector similarity ensures semantic relevance
    
Formula:
    hybrid_score = (0.6 × topic_score) + (0.4 × vector_similarity)

Flow:
    [Module 2] Smart Filter gives us top chunks + topic scores
        ↓
    [This Module] Get vector similarities for those chunks
        ↓
    Combine scores using weights
        ↓
    Re-rank by hybrid score
        ↓
    Return final ranked chunks
"""

import logging
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass
from smart_chunk_filter import ScoredChunk

logger = logging.getLogger(__name__)


@dataclass
class HybridScoredChunk:
    """A chunk with hybrid relevance score."""
    chunk_id: str
    text: str
    page_url: str
    section_heading: str
    page_title: str
    
    # Original topic-based score
    topic_score: float
    
    # Vector similarity from FAISS
    vector_similarity: float
    
    # Hybrid combination
    hybrid_score: float
    
    # Weights used
    topic_weight: float = 0.6
    vector_weight: float = 0.4
    
    # Metadata
    token_estimate: int = 0
    rank: int = 0
    score_breakdown: dict = None


class HybridRanker:
    """
    Re-ranks chunks using hybrid scoring combining topic relevance and vector similarity.
    
    Features:
    - Weighted combination of topic + vector scores
    - Confidence in each signal
    - Transparency (shows score breakdown)
    - Adaptive weighting (optional)
    """
    
    def __init__(self, topic_weight: float = 0.6, vector_weight: float = 0.4):
        """
        Initialize hybrid ranker.
        
        Args:
            topic_weight: Weight for topic-based relevance (0.0-1.0), default 0.6
            vector_weight: Weight for vector similarity (0.0-1.0), default 0.4
        """
        if not (0 <= topic_weight <= 1 and 0 <= vector_weight <= 1):
            raise ValueError("Weights must be between 0 and 1")
        
        if abs((topic_weight + vector_weight) - 1.0) > 0.01:
            raise ValueError("Weights must sum to 1.0")
        
        self.topic_weight = topic_weight
        self.vector_weight = vector_weight
        logger.info(
            f"[INIT] HybridRanker: topic={topic_weight}, vector={vector_weight}"
        )
    
    def rank_chunks(
        self,
        scored_chunks: List[ScoredChunk],
        vector_similarities: List[float]
    ) -> List[HybridScoredChunk]:
        """
        Rank chunks using hybrid scoring.
        
        Args:
            scored_chunks: List of chunks with topic-based scores (from Module 2)
            vector_similarities: List of vector similarity scores from FAISS
                                (should be same length as scored_chunks)
        
        Returns:
            List of HybridScoredChunk objects, re-ranked by hybrid score
        """
        
        if len(scored_chunks) != len(vector_similarities):
            raise ValueError(
                f"Mismatch: {len(scored_chunks)} chunks but "
                f"{len(vector_similarities)} similarities"
            )
        
        if not scored_chunks:
            logger.warning("No chunks to rank")
            return []
        
        hybrid_chunks = []
        
        for idx, (chunk, similarity) in enumerate(zip(scored_chunks, vector_similarities)):
            # Get topic score (normalized to 0-1)
            topic_score_norm = self._normalize_score(chunk.final_score, max_score=10.0)
            
            # Vector similarity is already in 0-1 range
            vector_sim_norm = max(0.0, min(1.0, similarity))
            
            # Calculate hybrid score
            hybrid_score = (
                (self.topic_weight * topic_score_norm) +
                (self.vector_weight * vector_sim_norm)
            )
            
            hybrid_chunk = HybridScoredChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                page_url=chunk.page_url,
                section_heading=chunk.section_heading,
                page_title=chunk.page_title,
                topic_score=topic_score_norm,
                vector_similarity=vector_sim_norm,
                hybrid_score=hybrid_score,
                topic_weight=self.topic_weight,
                vector_weight=self.vector_weight,
                token_estimate=chunk.token_estimate,
                score_breakdown={
                    'original_topic_score': chunk.final_score,
                    'topic_score_normalized': topic_score_norm,
                    'vector_similarity': vector_sim_norm,
                    'hybrid_score': hybrid_score,
                    'calculation': (
                        f"{self.topic_weight} × {topic_score_norm:.2f} + "
                        f"{self.vector_weight} × {vector_sim_norm:.2f} = "
                        f"{hybrid_score:.2f}"
                    )
                }
            )
            hybrid_chunks.append(hybrid_chunk)
        
        # Sort by hybrid score (highest first)
        hybrid_chunks.sort(key=lambda x: x.hybrid_score, reverse=True)
        
        # Add rank
        for rank, chunk in enumerate(hybrid_chunks, 1):
            chunk.rank = rank
        
        logger.info(
            f"[HYBRID RANKING] Re-ranked {len(hybrid_chunks)} chunks | "
            f"Score range: {hybrid_chunks[0].hybrid_score:.2f} - "
            f"{hybrid_chunks[-1].hybrid_score:.2f}"
        )
        
        return hybrid_chunks
    
    def _normalize_score(self, score: float, max_score: float = 10.0) -> float:
        """
        Normalize a score to 0-1 range.
        
        Args:
            score: Raw score value
            max_score: Maximum possible score
            
        Returns:
            Normalized score in 0-1 range
        """
        if max_score <= 0:
            return 0.0
        normalized = score / max_score
        return max(0.0, min(1.0, normalized))
    
    def get_confidence_signal(
        self,
        topic_score: float,
        vector_score: float
    ) -> str:
        """
        Get confidence signal based on agreement between topic and vector scores.
        
        High confidence: Both signals strong and agree
        Medium confidence: One signal strong, other moderate
        Low confidence: Signals disagree or both weak
        """
        
        topic_strong = topic_score > 0.7
        vector_strong = vector_score > 0.7
        
        if topic_strong and vector_strong:
            return "HIGH"
        elif (topic_strong and vector_score > 0.4) or (vector_strong and topic_score > 0.4):
            return "MEDIUM"
        else:
            return "LOW"


def create_hybrid_ranker(
    topic_weight: float = 0.6,
    vector_weight: float = 0.4
) -> HybridRanker:
    """
    Factory function to create a hybrid ranker.
    
    Args:
        topic_weight: Weight for topic-based scores (default 0.6 = 60%)
        vector_weight: Weight for vector similarity (default 0.4 = 40%)
    
    Returns:
        Initialized HybridRanker instance
    """
    return HybridRanker(topic_weight, vector_weight)
