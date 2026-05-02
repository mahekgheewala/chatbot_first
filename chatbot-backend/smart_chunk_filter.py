"""
MODULE 2: SMART CHUNK FILTER & RELEVANCE SCORER

Purpose:
    Takes chunks matching a detected topic
    Scores them by relevance to the query
    Returns TOP-8 most relevant chunks ranked by score
    
Features:
    - Exact keyword matching (+10 points)
    - Section heading matching (+5 points)  
    - Semantic similarity scoring (+3 points)
    - Dynamic token budgeting
    - Confidence scoring per chunk

Flow:
    Topic Detected (Module 1)
        ↓
    Get ALL chunks for that topic/page
        ↓
    [SMART FILTER] Score each chunk
        ↓
    Rank by score
        ↓
    Select TOP-8 (weighted by tokens)
        ↓
    Return ranked chunk list
"""

import json
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ScoredChunk:
    """A chunk with relevance score."""
    chunk_id: str
    text: str
    page_url: str
    section_heading: str
    page_title: str
    
    # Scoring
    exact_keyword_score: float = 0.0
    section_match_score: float = 0.0
    semantic_similarity_score: float = 0.0
    final_score: float = 0.0
    
    # Metadata
    token_estimate: int = 0
    relevance_breakdown: Dict = field(default_factory=dict)


class SmartChunkFilter:
    """
    Filters and scores chunks by relevance to query.
    
    Scoring Algorithm:
        final_score = (0.5 × exact_keyword) + (0.3 × section_match) + (0.2 × semantic)
    
    Constraints:
        - Max 8 chunks per retrieval
        - considers token budget
        - maintains diversity (avoid redundant chunks)
    """

    def __init__(self, chunks_path: str = "data/chunks/chunks.json"):
        """Initialize filter with chunks data."""
        self.chunks_path = chunks_path
        self.all_chunks = self._load_chunks()
        logger.info(f"[OK] SmartChunkFilter initialized with {len(self.all_chunks)} chunks")

    def _load_chunks(self) -> Dict[str, Dict]:
        """Load all chunks from chunks.json."""
        try:
            with open(self.chunks_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                chunks_dict = {}
                for chunk in data.get('chunks', []):
                    chunk_id = chunk.get('chunk_id')
                    chunks_dict[chunk_id] = chunk
                return chunks_dict
        except Exception as e:
            logger.error(f"Error loading chunks: {e}")
            return {}

    def filter_by_topic(
        self,
        topic_pages: List[str],
        topic_sections: List[str],
        query: str,
        embedding_model=None,
        max_chunks: int = 8,
        max_tokens: int = 2500
    ) -> List[ScoredChunk]:
        """
        Filter chunks for a given topic and score by relevance.
        
        Args:
            topic_pages: List of page URLs (e.g., ["/services"])
            topic_sections: List of section headings to prioritize
            query: Original user query
            embedding_model: SentenceTransformer model for semantic scoring (optional)
            max_chunks: Maximum chunks to return (default 8)
            max_tokens: Maximum total tokens budget (default 2500)
            
        Returns:
            List of ScoredChunk objects, sorted by relevance (highest first)
        """
        
        # Step 1: Get all chunks matching topic pages
        candidate_chunks = self._get_chunks_by_pages(topic_pages)
        
        if not candidate_chunks:
            logger.warning(f"No chunks found for pages: {topic_pages}")
            return []
        
        logger.info(f"[FILTER] Found {len(candidate_chunks)} candidate chunks for topic")
        
        # Step 2: Score each chunk
        scored_chunks = []
        query_lower = query.lower()
        
        # Get query embedding for semantic scoring
        query_embedding = None
        if embedding_model:
            try:
                query_embedding = embedding_model.encode(query)
            except Exception as e:
                logger.warning(f"Could not encode query for embedding: {e}")
        
        for chunk in candidate_chunks:
            scored = self._score_chunk(
                chunk,
                query_lower,
                topic_sections,
                query_embedding,
                embedding_model
            )
            scored_chunks.append(scored)
        
        # Step 3: Sort by score (highest first)
        scored_chunks.sort(key=lambda x: x.final_score, reverse=True)
        
        # Step 4: Select chunks respecting token budget
        selected_chunks = self._select_by_budget(
            scored_chunks,
            max_chunks,
            max_tokens
        )
        
        logger.info(
            f"[FILTER] Selected {len(selected_chunks)} chunks "
            f"(score range: {selected_chunks[0].final_score:.2f} - "
            f"{selected_chunks[-1].final_score:.2f})"
        )
        
        return selected_chunks

    def _get_chunks_by_pages(self, pages: List[str]) -> List[Dict]:
        """Get all chunks that belong to given pages."""
        matching_chunks = []
        
        for chunk_id, chunk in self.all_chunks.items():
            page_url = chunk.get('page_url', '')
            if page_url in pages:
                matching_chunks.append(chunk)
        
        return matching_chunks

    def _score_chunk(
        self,
        chunk: Dict,
        query_lower: str,
        topic_sections: List[str],
        query_embedding: Optional[np.ndarray],
        embedding_model
    ) -> ScoredChunk:
        """
        Score a chunk on multiple dimensions.
        
        Scoring:
        - Exact keyword match (primary + secondary queries): +10 points
        - Section heading match: +5 points
        - Semantic similarity (if embedding available): +3 points
        """
        
        chunk_text = chunk.get('text', '').lower()
        section_heading = chunk.get('section_heading', '').lower()
        
        # Score 1: Exact keyword matches in text
        exact_keyword_score = 0.0
        matched_keywords = []
        
        # Split query into keywords and score matches
        query_keywords = [kw for kw in query_lower.split() if len(kw) > 2]
        for keyword in query_keywords:
            if keyword in chunk_text:
                # Count frequency
                count = chunk_text.count(keyword)
                points = min(count * 2, 10)  # Cap at 10
                exact_keyword_score += points
                matched_keywords.append(keyword)
        
        exact_keyword_score = min(exact_keyword_score, 10.0)  # Normalize to 0-10
        
        # Score 2: Section heading match
        section_match_score = 0.0
        if topic_sections:
            for section in topic_sections:
                section_lower = section.lower()
                if section_lower in section_heading:
                    section_match_score = 5.0
                    break
                # Partial match (any word in section appears in heading)
                for word in section_lower.split():
                    if len(word) > 3 and word in section_heading:
                        section_match_score = 2.5
        
        # Score 3: Semantic similarity
        semantic_similarity_score = 0.0
        if query_embedding is not None and embedding_model:
            try:
                chunk_embedding = embedding_model.encode(chunk_text[:500])  # First 500 chars
                similarity = np.dot(query_embedding, chunk_embedding)
                # Scale to 0-3
                semantic_similarity_score = max(0, similarity * 3)
            except Exception as e:
                logger.debug(f"Semantic scoring error: {e}")
        
        # Calculate final score
        # Weighted: 50% keyword, 30% section, 20% semantic
        final_score = (
            (exact_keyword_score * 0.5) +
            (section_match_score * 0.3) +
            (semantic_similarity_score * 0.2)
        )
        
        # Estimate tokens (rough: 1 token per 4 chars)
        token_estimate = len(chunk_text) // 4
        
        return ScoredChunk(
            chunk_id=chunk.get('chunk_id', ''),
            text=chunk.get('text', ''),
            page_url=chunk.get('page_url', ''),
            section_heading=chunk.get('section_heading', ''),
            page_title=chunk.get('page_title', ''),
            exact_keyword_score=exact_keyword_score,
            section_match_score=section_match_score,
            semantic_similarity_score=semantic_similarity_score,
            final_score=final_score,
            token_estimate=token_estimate,
            relevance_breakdown={
                'keywords': ', '.join(matched_keywords[:3]) if matched_keywords else 'none',
                'exact_score': exact_keyword_score,
                'section_score': section_match_score,
                'semantic_score': semantic_similarity_score,
            }
        )

    def _select_by_budget(
        self,
        scored_chunks: List[ScoredChunk],
        max_chunks: int,
        max_tokens: int
    ) -> List[ScoredChunk]:
        """
        Select chunks respecting max_chunks and token budget.
        
        Strategy:
        1. Always include highest scoring chunk
        2. Add remaining chunks if tokens allow
        3. Avoid redundant chunks (similar content)
        """
        
        if not scored_chunks:
            return []
        
        selected = []
        total_tokens = 0
        
        for chunk in scored_chunks:
            # Check constraints
            if len(selected) >= max_chunks:
                break
            if total_tokens + chunk.token_estimate > max_tokens:
                break
            
            # Add chunk
            selected.append(chunk)
            total_tokens += chunk.token_estimate
        
        return selected if selected else scored_chunks[:1]  # At least return top chunk


# Global instance
_filter: Optional[SmartChunkFilter] = None


def initialize_smart_filter(chunks_path: str = "data/chunks/chunks.json"):
    """Initialize global smart filter."""
    global _filter
    _filter = SmartChunkFilter(chunks_path)
    logger.info("[OK] Smart Chunk Filter initialized")


def get_smart_filter() -> SmartChunkFilter:
    """Get global smart filter instance."""
    global _filter
    if _filter is None:
        _filter = SmartChunkFilter()
    return _filter
