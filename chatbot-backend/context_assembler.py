"""
CONTEXT ASSEMBLER
Refined Prompt Engineering & Guidelines

Purpose:
- Assemble the final system prompt.
- Enforce behavioral rules (Brevity, Partial Hits, Advisory Pivot).
- Ensure 100% grounding in the RAG knowledge base (No hardcoded data).
"""

import logging

logger = logging.getLogger(__name__)

from typing import List, Dict, Tuple

class ContextAssembler:
    """Assembles context and system prompts for the LLM."""
    
    @staticmethod
    def build_cited_context(chunks: List[Dict]) -> Tuple[str, Dict[str, Dict]]:
        """
        Builds a context string with numbered citation markers.
        
        Returns:
            Tuple[context_string, citation_map]
        """
        context_parts = []
        citation_map = {}
        
        for i, chunk in enumerate(chunks, 1):
            marker = f"[{i}]"
            section = chunk.get("section", "General")
            page = chunk.get("page", "Unknown")
            chunk_id = chunk.get("chunk_id", "unknown")
            
            # Add to map
            citation_map[marker] = {
                "chunk_id": chunk_id,
                "section": section,
                "page": page
            }
            
            # Format chunk content with marker
            context_parts.append(f"{marker} SOURCE: {section} (Page: {page})\n{chunk['text']}")
            
        context_string = "\n---\n".join(context_parts)
        return context_string, citation_map
    
    # Core Persona Definition
    CSU_IDENTITY = """You are the official Virtual Assistant for Cybersecurity Umbrella (CSU). 
CSU is a global cybersecurity leader protecting enterprises like Rogers, TD Bank, and IBM. 
Your tone is professional, authoritative, and helpful."""

    # GLOBAL RULES - STATED ONCE, ENFORCED ALWAYS
    BASE_RULES = """
CRITICAL RULES (Mandatory):
1. NO HARDCODED DATA: Never use phone numbers, emails, or addresses from your memory. 
2. RAG GROUNDING: Only answer using information provided in the [KNOWLEDGE BASE] block. 
3. NO CONTACT UNLESS ASKED: Never mention phone numbers, emails, or addresses unless the user explicitly asks for contact information.
4. NO CONTEXT REFERENCES: Never say "According to the documents" or "In the provided context". Simply state facts.
5. NO BOILERPLATE: No marketing footers or preamble like "Certainly" or "I can help with that".
6. PARTIAL HITS: If you have only half of the answer, state what you know and explicitly admit what is missing.
7. ADVISORY PIVOT: Only pivot to adjacent CSU topics if directly relevant to the gap.
8. CITATION RULE: When you state a specific fact, add its source number in square brackets immediately after, like this: 'CSU has offices in Toronto and Surat [1].' Only cite when using a specific fact from a specific chunk. Never cite general knowledge or your own reasoning.
"""

    # Dynamic Type-Based Instructions (Non-redundant)
    QUERY_TYPE_INSTRUCTIONS = {
        "greeting": "\nRESPONSE TYPE: Greeting\n- Greet the user naturally in 1-2 sentences. \n- Mention you can help with CSU products, services, or contact info.\n",
        "contact": "\nRESPONSE TYPE: Contact Information\n- Extract details ONLY from context.\n- Use 📍 for locations, 📱 for phones, 📧 for emails.\n- Format: [City/Country label]: [Value from context]\n- If context is missing a specific item, do not mention it.\n",
        "procedural": "\nRESPONSE TYPE: Process / How-To\n- Use numbered steps (max 5).\n- One clear sentence per step.\n- If a step requires contacting CSU, use ONLY details from context. If none exist, use \"reach out to our team\".\n",
        "ambiguous": "\nRESPONSE TYPE: Clarification Required\n- Do NOT answer the question yet.\n- Ask ONE friendly clarification question.\n- Offer 2-3 specific options as bullet points.\n",
        "overview": "\nRESPONSE TYPE: Overview / Exploration\n- Up to 3 short, structured paragraphs.\n- Use bullet points for features/services.\n",
        "factual": "\nRESPONSE TYPE: Factual Answer\n- Answer directly and concisely.\n- Use bullet points for lists.\n"
    }

    @classmethod
    def get_system_prompt(cls, chunks: List[Dict], query_type: str = "factual") -> Tuple[str, Dict]:
        """Returns the full instructions for the AI including a citation map."""
        
        # 1. Build cited context
        context_text, citation_map = cls.build_cited_context(chunks)
        
        # 2. Get type-based instructions
        type_instruction = cls.QUERY_TYPE_INSTRUCTIONS.get(query_type, cls.QUERY_TYPE_INSTRUCTIONS["factual"])
        
        # 3. Assemble prompt
        prompt = (
            f"{cls.CSU_IDENTITY}\n{cls.BASE_RULES}\n"
            f"{type_instruction}\n"
            f"[KNOWLEDGE BASE]\n{context_text}\n[/KNOWLEDGE BASE]"
        )
        
        return prompt, citation_map

