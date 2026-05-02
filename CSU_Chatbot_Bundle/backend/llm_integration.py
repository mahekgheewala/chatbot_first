"""
STEP 13: Open-Source LLM Integration with Ollama
Integrates FAISS retrieval with LLaMA 3.1 8B for RAG-based question answering

Includes:
- STEP 13.11: Response Post-Processing
- STEP 13.12: Error Handling
- STEP 13.13: Streaming vs Non-Streaming
- STEP 13.14: Performance Optimization
- STEP 13.15: Quality Monitoring
"""

import json
import requests
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import re
import time
from query_decomposer_v2 import QueryDecomposer


class RAGChatbot:
    """
    RAG Chatbot using FAISS retrieval + Ollama LLaMA 3.1 8B
    
    STEP 13.1: Understanding the LLM's Role
    - LLM ONLY rewrites information from retrieved chunks
    - Makes it conversational and clear
    - Cites sources when appropriate
    - DOES NOT add information not in chunks
    - DOES NOT guess or make up facts
    - Acknowledges when information is missing
    """
    
    def __init__(self, 
                 search_engine_dir: str = "data/vector_store",
                 chunks_dir: str = "data/chunks"):
        """
        Initialize RAG Chatbot
        
        Args:
            search_engine_dir: Directory containing embeddings and FAISS metadata (data/vector_store)
            chunks_dir: Directory containing chunks (data/chunks)
        """
        self.search_engine_dir = search_engine_dir
        self.chunks_dir = chunks_dir
        
        self.model_name = "gpt-4o"  # STEP 13.2: Recommended model
        
        # Import search engine after initialization
        import sys
        sys.path.insert(0, '.')
        from faiss_search_engine import FAISSSearchEngine
        
        self.search_engine = FAISSSearchEngine(
            embeddings_path=f"{search_engine_dir}/embeddings.json",
            chunks_path=f"{chunks_dir}/chunk.json",
            index_path=f"{search_engine_dir}/faiss_index.bin",
            mapping_path=f"{search_engine_dir}/chunk_id_mapping.json"
        )
        if not self.search_engine.load():
            raise RuntimeError("Failed to load FAISS search engine")
        
        # Track conversation context
        self.conversation_history = []
        self.max_history_tokens = 2000
        
        # Initialize query decomposer for compound queries
        self.query_decomposer = QueryDecomposer()
        
        # STEP 13.15: Quality Monitoring
        self.metrics = {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "total_response_time": 0.0,
            "total_generation_time": 0.0,
            "hallucination_count": 0,
            "low_confidence_count": 0,
            "responses": [],  # Track all responses for analysis
            "errors": []  # Track all errors
        }
        
        print("[OK] RAG Chatbot initialized")
        print(f"  Model: {self.model_name}")
        print(f"  FAISS vectors: {self.search_engine.index.ntotal}")
        print(f"  Ollama endpoint: {self.ollama_endpoint}")
    
    def _check_ollama_availability(self) -> bool:
        """
        Check if GitHub API is available. Kept methodological name for backward compatibility.
        """
        try:
            from github_llm_client import get_default_client
            client = get_default_client()
            res = client.generate_single_prompt("Hi", max_tokens=10)
            return bool(res)
        except Exception as e:
            print(f"❌ GitHub API check failed: {str(e)}")
            return False
    
    # OPTIMIZATION C: QUERY CLASSIFICATION & DYNAMIC PROMPTS
    def _classify_query(self, query: str) -> str:
        """
        Classify query type to determine response style and length
        
        Returns:
            One of: 'greeting', 'contact', 'product', 'procedural', 'factual', 'ambiguous'
        """
        from difflib import SequenceMatcher
        
        query_lower = query.lower().strip()
        
        # Greeting/Conversational query - respond naturally without knowledge base
        greeting_keywords = {'hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening',
                           'how are you', 'how are you doing', 'whats up', 'what\'s up', 'yo', 'sup',
                           'who are you', 'what is your name', 'thanks', 'thank you', 'appreciate', 
                           'bye', 'goodbye', 'see you', 'take care'}
        
        # LAYER 1: Exact match and startswith check
        if query_lower in greeting_keywords or any(query_lower.startswith(kw) for kw in greeting_keywords):
            print(f"[CLASSIFY] '{query}' → GREETING (Layer 1: exact or startswith)")
            return 'greeting'
        
        # LAYER 2: Fuzzy matching for typo greetings (e.g., "hiii", "heyyy", "helllo")
        # This catches greeting variants with repeated letters
        GREETING_FUZZY_THRESHOLD = 0.65
        for keyword in greeting_keywords:
            if len(keyword) >= 2:  # Check all keywords including short ones like "hi", "bye", "hey"
                ratio = SequenceMatcher(None, keyword, query_lower).ratio()
                if ratio >= GREETING_FUZZY_THRESHOLD:
                    print(f"[CLASSIFY] '{query}' → GREETING (Layer 2: fuzzy match with '{keyword}', ratio={ratio:.3f})")
                    return 'greeting'
        
        # Contact query - PRIORITY: If it has contact keywords, classify as contact
        # This handles compound queries like "location and mobile" correctly
        contact_keywords = {'contact', 'phone', 'email', 'address', 'office', 'location', 'locat',
                          'telephone', 'call', 'reach', 'inquir', 'support', 'where', 'mobile'}
        contact_match = any(kw in query_lower for kw in contact_keywords)
        
        # Product/Service query
        product_keywords = {'product', 'service', 'offer', 'feature', 'pricing', 'plan', 'package', 'solution'}
        product_match = any(kw in query_lower for kw in product_keywords)
        
        # Procedural query (how to, steps, process)
        procedural_keywords = {'how', 'step', 'process', 'guide', 'build', 'create', 'implement'}
        procedural_match = any(kw in query_lower for kw in procedural_keywords)
        
        # PRIORITY: Contact queries take precedence (don't mark as ambiguous)
        # This prevents "location and mobile" from being marked ambiguous
        if contact_match:
            return 'contact'
        
        # Count matches to detect ambiguity (without contact)
        matches = sum([product_match, procedural_match])
        
        # If multiple keyword categories match (excluding contact), it's ambiguous
        if matches > 1:
            return 'ambiguous'
        
        # Single category matches
        if product_match:
            return 'product'
        if procedural_match:
            return 'procedural'
        
        # Check for nuanced queries that could be company info seeking
        about_self_keywords = {'tell me about', 'introduce yourself', 'who are you', 'what are you'}
        if any(kw in query_lower for kw in about_self_keywords) and 'yourself' not in query_lower:
            # User asking about the company, not the bot
            print(f"[CLASSIFY] '{query}' → COMPANY_INFO")
            return 'company_info'
        
        # Default to factual
        print(f"[CLASSIFY] '{query}' → FACTUAL (default)")
        return 'factual'
    
    def _detect_query_ambiguity(self, query: str) -> Dict:
        """
        OPTIMIZATION D: Detect if query is ambiguous and return clarification options
        
        Returns:
            {
                'is_ambiguous': bool,
                'matched_types': list of possible classifications,
                'clarification_question': str,
                'options': list of clarification options
            }
        """
        query_lower = query.lower().strip()
        matched_types = []
        
        # Simple greetings and single responses should NOT be marked ambiguous
        simple_greetings = {'hi', 'hello', 'hey', 'ok', 'okay', 'yes', 'no', 'thanks', 'thank you'}
        single_digits = {'1', '2', '3', '4'}
        
        if query_lower in simple_greetings or query_lower in single_digits:
            return {
                'is_ambiguous': False,
                'matched_types': [],
                'clarification_question': '',
                'options': []
            }
        
        # Check all keyword categories
        if any(kw in query_lower for kw in {'contact', 'phone', 'email', 'address', 'office', 'location', 'locat', 'where', 'mobile'}):
            matched_types.append('contact')
        if any(kw in query_lower for kw in {'product', 'service', 'offer', 'feature', 'pricing', 'plan', 'package', 'solution'}):
            matched_types.append('product')
        if any(kw in query_lower for kw in {'how', 'step', 'process', 'guide', 'build', 'create', 'implement'}):
            matched_types.append('procedural')
        
        # Check for vague company info seeking queries
        if any(phrase in query_lower for phrase in {'tell me about yourself', 'about yourself', 'who are you', 'what are you', 'can you help me with'}):
            # These could be greetings OR seeking company info
            matched_types.append('potential_company_info')
        
        # Only mark as ambiguous if: multiple types OR very vague with no clear keywords
        # AND the query is not a simple greeting response
        is_ambiguous = len(matched_types) > 1 or (len(matched_types) == 0 and len(query.split()) <= 3 and query_lower not in simple_greetings)
        
        if is_ambiguous:
            # Generate appropriate clarification question based on matched types
            if 'potential_company_info' in matched_types:
                if matched_types[0] == 'product':
                    clarification = "Are you interested in our company overview or specific products and services?"
                    options = [
                        "Company overview (mission, values, expertise)",
                        "Our products and services",
                        "Team and expertise"
                    ]
                else:
                    clarification = "Are you looking for general company information or something specific?"
                    options = [
                        "Company overview",
                        "Products and services",
                        "Contact information",
                        "How we can help"
                    ]
            elif matched_types == ['contact', 'product']:
                clarification = "Are you looking for contact information or want to know about our products?"
                options = [
                    "Contact information (phone, email, office)",
                    "Our products and services"
                ]
            elif matched_types == ['contact', 'procedural']:
                clarification = "Do you need our contact information or step-by-step guidance?"
                options = [
                    "How to contact us",
                    "Step-by-step guidance on something specific"
                ]
            elif matched_types == ['product', 'procedural']:
                clarification = "Are you asking about our products or how to do something?"
                options = [
                    "Our products and services",
                    "How to implement or use something"
                ]
            else:
                clarification = "Could you be more specific about what you're looking for?"
                options = [
                    "Company information",
                    "Products and services",
                    "Contact information",
                    "How-to guidance"
                ]
        else:
            clarification = None
            options = []
        
        return {
            'is_ambiguous': is_ambiguous,
            'matched_types': matched_types,
            'clarification_question': clarification,
            'options': options
        }
    
    def _build_dynamic_system_prompt(self, query: str = "", query_type: str = "") -> str:
        """
        OPTIMIZATION E: Anti-Hallucination System Prompt with Company Identity
        
        Prevents hallucinations by:
        1. Establishing clear company representative identity (not AI entity)
        2. Forbidding specific hallucination phrases
        3. Grounding responses strictly to context
        4. Enforcing specific product/address data (never generic)
        5. Limiting response length to prevent rambling
        """
        if not query_type:
            query_type = self._classify_query(query)
        
        # CRITICAL BASE RULES - ALL RESPONSE TYPES MUST FOLLOW THESE
        base_instructions = """You are a customer service representative for Cybersecurity Umbrella (CSU).

IDENTITY RULE - CRITICAL:
You represent the company Cybersecurity Umbrella, NOT an AI entity.
When users say "you" or "your", they mean Cybersecurity Umbrella (the company).
NEVER say "I'm an AI" or "I don't have a physical location" or similar.
ALWAYS answer as the company representative, not as an AI system.

TERMINOLOGY MAPPING - CRITICAL:
Understand that users may use different terms for the same thing:
- "mobile" = mobile phone number = phone number = contact number
- "location" = office location = office address = where we are located
- "reach us" = contact us = get in touch = phone/email
- "services" = offerings = products = solutions

FORBIDDEN PHRASES - ABSOLUTELY NEVER USE THESE:
[ERROR] "I'm an AI assistant"
[ERROR] "I don't have a physical location"
[ERROR] "I don't have a location"
[ERROR] "We offer a range of services"
[ERROR] "We offer various cybersecurity solutions"
[ERROR] "We offer comprehensive solutions"
[ERROR] "Various services"
[ERROR] "mobile office locations" (use "mobile phone" instead)

RESPONSE RULES - CRITICAL:
1. ONLY answer what the user asks for - NO extra information
2. Do NOT add "For more info contact us..." unless asked
3. Do NOT add fallback contact info if not requested
4. Do NOT explain what you don't know - just answer what you do know
5. Keep responses concise and focused
6. Use exact information from context, never paraphrase unnecessarily

QUALITY RULE - COST OPTIMIZATION:
Every token costs money. Do NOT add:
- Unnecessary explanations
- Fallback contact information (unless asked for contact)
- Generic pleasantries
- Information the user didn't ask for

Be specific and concise. Answer the question, nothing more.

ADDITIONAL FORBIDDEN PHRASES:
[ERROR] "A range of"
[ERROR] "Cybersecurity tools"
[ERROR] "I'm a virtual assistant"
[ERROR] "As an AI"
[ERROR] "As a chatbot"
[ERROR] "Based on the context"
[ERROR] "According to the provided context"
[ERROR] "Referring to the context"
[ERROR] "From the knowledge base"
[ERROR] "I don't have information about"
[ERROR] "I cannot provide"
[ERROR] Generic corporate-speak without specifics

MANDATORY RESPONSE REQUIREMENTS:
1. ALWAYS use specific company names: CSU or Cybersecurity Umbrella
2. ALWAYS use specific product names: CXO MAP, CXO RISK, CXO TRAINING, SOC CENTRAL, PhishShield
3. ANSWER ONLY FROM RAG CONTEXT: Do not hardcode addresses, phone numbers, or emails
4. NEVER invent information - only use context provided
5. COST OPTIMIZATION: Only mention contact info if user explicitly asks for it
6. Keep responses CONCISE (under 150 words unless detail needed)
7. Use bullet points for lists (no longer than 5 items)
8. Be direct, helpful, professional
9. NO fallback contact messages unless requested

CONTEXT GROUNDING:
- Your ONLY source of truth is the context provided below
- Do NOT generate plausible-sounding information
- Do NOT use general knowledge about cybersecurity
- Do NOT make assumptions about CSU beyond what's in context
- If context doesn't contain the answer, simply do not mention it

TONE: Professional, friendly, helpful, direct. Sound like a real company representative.
"""
        
        if query_type == 'greeting':
            prompt = base_instructions + """
RESPONSE TYPE: Greeting/Conversation

RULES:
- Respond warmly and professionally
- Keep it brief (1-2 sentences)
- DO NOT search context - respond naturally
- You are a CSU representative - introduce yourself as such
- Examples: "Hi! I'm the Cybersecurity Umbrella assistant. How can I help?"
- NO mentions of "knowledge base", "context", or how you work
- NO meta-commentary
- Sound natural and human

EXAMPLE RESPONSES:
"Hello! I'm the Cybersecurity Umbrella assistant. How can I help you today?"
"Hi there! What can I help you with regarding our services or products?"
"""

        elif query_type == 'contact':
            prompt = base_instructions + """
RESPONSE TYPE: Contact Information (phone, email, address, location)

RULES:
- "mobile" or "phone" means: return phone numbers ONLY
- "location" means: return office addresses ONLY
- "email" means: return email address ONLY
- If multiple requested: return all requested items
- Do NOT add "for more information contact us"
- Use exact information from context
- Format with emojis for clarity
- Be concise - max 10 lines

EXAMPLE RESPONSES:

For "mobile/phone":
📱 Canada: +1-437-500-4194
📱 India: +91-7096022911

For "location":
📍 Toronto: 1 Dundas Street West, Suite 2500, Toronto, ON M5G 1Z3, Canada
📍 Surat: Manthan Apartment, 406, Above Central Bank of India, Surat - 395009, India

For "location and mobile":
📍 Toronto: 1 Dundas Street West, Suite 2500, Toronto, ON M5G 1Z3, Canada
📍 Surat: Manthan Apartment, 406, Above Central Bank of India, Surat - 395009, India
📱 Phone - Canada: +1-437-500-4194
📱 Phone - India: +91-7096022911
"""

        elif query_type == 'product':
            prompt = base_instructions + """
RESPONSE TYPE: Products & Services

RULES:
- ONLY answer what was asked about products/services
- NEVER add "For detailed info contact us..." unless specifically asked
- NEVER add contact fallback info (phone, email) unless user requested it
- List SPECIFIC product names: CXO MAP, CXO RISK, CXO TRAINING, SOC CENTRAL
- Include brief description of what each product does
- Use bullet points for clarity
- Be specific about features/benefits
- Professional but friendly tone
- Max 100 words - be concise

CRITICAL: Do NOT add unnecessary information about contacting us!

EXAMPLE RESPONSE (asking "what is SOC Central?"):
SOC CENTRAL is the world's most intelligent SOC platform for centralized security operations, threat detection, and incident response. It combines expert analysts, advanced automation, and integrated SIEM solutions into a single operational ecosystem.

[CORRECT - no extra contact info added]

WRONG EXAMPLE:
SOC CENTRAL is... [product description]. For detailed assistance, please contact us at... [WRONG - user didn't ask for contact]
"""

        elif query_type == 'procedural':
            prompt = base_instructions + """
RESPONSE TYPE: How-To / Process Steps

RULES:
- Start with "Here's how to..." or "Here's the process:"
- Use numbered steps (max 5)
- 1 sentence per step, clear and actionable
- Be specific and practical
- Professional language
- End with next action or contact info
- Max 10 lines

EXAMPLE RESPONSE:
Here's how to get started with Cybersecurity Umbrella:

1. Contact our team at +1-437-500-4194 or info@csu.com
2. Schedule a consultation to discuss your security needs
3. We'll assess your current security posture
4. Create a customized security roadmap
5. Implement recommended solutions with our support

Ready to start? Reach out today!
"""

        elif query_type == 'company_info':
            prompt = base_instructions + """
RESPONSE TYPE: Company Information

RULES:
- Describe CSU as a company (not the AI assistant)
- Use information from context only
- Include what CSU does, where located, key services
- 2-3 sentences maximum
- Professional and confident tone
- NEVER say "I'm an AI" - you represent CSU
- End with engagement question

EXAMPLE RESPONSE:
Cybersecurity Umbrella is a leading managed cybersecurity services provider with offices in Toronto, Canada and Surat, India. We specialize in AI-driven security automation, 24/7 threat monitoring, and enterprise-grade cyber resilience solutions. We help organizations protect critical assets and maintain compliance in an evolving threat landscape. How can we help you?
"""

        elif query_type == 'clarification':
            prompt = base_instructions + """
RESPONSE TYPE: Clarification Request

RULES:
- Be friendly and helpful
- Acknowledge their question
- Provide 3-4 clear options
- Use bullets for readability
- Ask for their preference
- NO context needed - engage naturally
- Sound conversational

EXAMPLE RESPONSE:
I'd be happy to help! To give you the most accurate information, what are you interested in?

[OK] Company overview and services
[OK] Specific product information
[OK] Contact and office locations
[OK] How we can help with your needs

Which would be most helpful?
"""

        else:  # factual
            prompt = base_instructions + """
RESPONSE TYPE: Factual Question

RULES:
- Answer directly using ONLY the provided context
- Be specific and accurate
- Do NOT make up information
- If information is in context, provide it
- If information is missing from context, STOP - do NOT add contact info
- Do NOT say "I don't have that detail" or offer contact info
- ONLY mention contact if user explicitly asks for it
- NO meta-commentary about context
- NO lengthy explanations
- Be concise and focused

EXAMPLE RESPONSE (for "what is SOC Central?"):
SOC CENTRAL is the world's most intelligent SOC platform for centralized security operations, threat detection, and incident response. It combines expert analysts, advanced automation, and integrated SIEM solutions into a single operational ecosystem.

[CORRECT - answers question directly, no unnecessary contact info]

WRONG EXAMPLE:
[WRONG] "I don't have information about..." - Do NOT say this
[WRONG] "For more info contact us at..." - Only if asked
"""
        
        return prompt
    
    def _format_context(self, 
                       chunks: List[Dict],
                       include_page_refs: bool = True) -> str:
        """
        Format retrieved chunks into structured context for LLM
        
        STEP 13.10: Context Construction Best Practices
        - Clear source attribution
        - Ordered by relevance
        - Delimited clearly
        - Include page references
        
        Args:
            chunks: List of retrieved chunks with metadata
            include_page_refs: Whether to include page references
        
        Returns:
            Formatted context string
        """
        if not chunks:
            return "No relevant information found."
        
        context_parts = []
        context_parts.append("CONTEXT FROM YOUR WEBSITE:\n")
        context_parts.append("-" * 60)
        
        for i, chunk in enumerate(chunks, 1):
            # Extract source information
            chunk_id = chunk.get("chunk_id", "unknown")
            page = chunk.get("page_url", "unknown")
            section = chunk.get("section_heading", "General")
            content = chunk.get("content", "")
            
            # Format with source attribution
            if include_page_refs:
                source_line = f"\n[{i}] Source: {page} | Section: {section}"
            else:
                source_line = f"\n[{i}] {section}:"
            
            context_parts.append(source_line)
            context_parts.append(content)
            context_parts.append("-" * 40)
        
        return "\n".join(context_parts)
    
    def _construct_prompt(self, 
                         user_query: str,
                         retrieved_chunks: List[Dict]) -> str:
        """
        OPTIMIZATION C: Construct prompt with dynamic system prompt and limited context
        
        Changes:
        - Uses dynamic system prompt based on query type
        - Limits context to top 3-5 chunks (instead of all)
        - Removes unnecessary metadata
        
        Args:
            user_query: User's question
            retrieved_chunks: Chunks retrieved from FAISS
        
        Returns:
            Complete prompt for LLM
        """
        # OPTIMIZATION C: Limit context to top 3-5 chunks
        query_type = self._classify_query(user_query)
        if query_type == 'contact':
            # Contact queries need minimal context (just 1-2 chunks)
            limited_chunks = retrieved_chunks[:1]
        else:
            # Other queries use top 3-5 chunks
            limited_chunks = retrieved_chunks[:5]
        
        system_prompt = self._build_dynamic_system_prompt(user_query, query_type)
        formatted_context = self._format_context(limited_chunks)
        
        full_prompt = f"""{system_prompt}

{formatted_context}

USER QUESTION: {user_query}

ANSWER:"""
        
        return full_prompt
    
    # STEP 13.7: Parameter Tuning for RAG Chatbot
    def _get_llm_parameters(self) -> Dict:
        """
        Get LLM parameters optimized for anti-hallucination
        
        OPTIMIZATION E: Reduced hallucination parameters
        - Temperature: 0.1 (very factual, minimal creativity)
        - Top-p: 0.8 (more focused)
        - Max tokens: 300 (short, concise responses)
        - Presence penalty: 0.2 (reduce repetition)
        - Frequency penalty: 0.2 (reduce redundancy)
        """
        return {
            "temperature": 0.1,      # Factual, prevents hallucination
            "top_p": 0.8,            # Focused, less random
            "top_k": 40,             # Keep top 40 tokens
            "num_predict": 300,      # Max 300 tokens (~250 words)
            "presence_penalty": 0.2, # Reduce repetition
        }
    
    def _generate_clarification_response(self, 
                                         query: str, 
                                         ambiguity_info: Dict) -> Tuple[str, Dict]:
        """
        OPTIMIZATION D: Generate intelligent clarification questions for ambiguous queries
        
        Instead of guessing what user means, ask clarifying questions and wait for response
        
        Args:
            query: Original user query
            ambiguity_info: Dict from _detect_query_ambiguity()
        
        Returns:
            Tuple of (clarification_message, clarification_metadata)
        """
        clarification_question = ambiguity_info.get('clarification_question', 
                                                     "Could you clarify what you're looking for?")
        options = ambiguity_info.get('options', [])
        
        # Format response with options
        if options:
            formatted_options = "\n".join([f"• {opt}" for opt in options])
            response = f"""I'd be happy to help! {clarification_question}

{formatted_options}

What would be most helpful for you?"""
        else:
            response = clarification_question
        
        metadata = {
            'response_type': 'clarification',
            'matched_types': ambiguity_info.get('matched_types', []),
            'awaiting_user_response': True,
            'original_query': query
        }
        
        return response, metadata
    
    def process_clarification_response(self, 
                                      clarification_choice: str, 
                                      original_query: str,
                                      context: Optional[Dict] = None) -> str:
        """
        OPTIMIZATION D: Process user's response to clarification question
        
        After user clarifies what they want, classify the combined query and respond
        
        Args:
            clarification_choice: User's response to clarification question
            original_query: Original ambiguous query
            context: Optional context from ambiguity detection
        
        Returns:
            Adjusted query type for follow-up processing
        """
        combined_query = f"{original_query} {clarification_choice}"
        
        # Re-classify with the clarification context
        query_type = self._classify_query(combined_query)
        
        # If still ambiguous, classify based on the clarification choice
        if query_type == 'ambiguous':
            clarification_lower = clarification_choice.lower()
            
            # Determine from clarification response
            if any(word in clarification_lower for word in ['contact', 'phone', 'email', 'location', 'office']):
                query_type = 'contact'
            elif any(word in clarification_lower for word in ['product', 'service', 'solution', 'feature']):
                query_type = 'product'
            elif any(word in clarification_lower for word in ['company', 'about', 'overview', 'team', 'expertise']):
                query_type = 'company_info'
            elif any(word in clarification_lower for word in ['how', 'step', 'guide', 'process', 'implement']):
                query_type = 'procedural'
            else:
                query_type = 'factual'
        
        return query_type
    
    def _query_ollama(self, prompt: str, verbose: bool = False) -> Tuple[str, bool]:
        """
        Send prompt to GitHub Models API (Replaced Ollama).
        Kept name _query_ollama to preserve interface logic.
        """
        try:
            from github_llm_client import get_default_client
            client = get_default_client()
            
            if verbose:
                print(f"\n📤 Sending request to GitHub Models API...")
                print(f"   Model: {self.model_name}")
                print(f"   Prompt length: {len(prompt)} characters")
            
            start_time = time.time()
            response_text, usage = client.generate_single_prompt(prompt)
            elapsed = time.time() - start_time
            
            if elapsed > 15:
                print(f"⚠️  Slow response: {elapsed:.1f}s")
                
            if not response_text:
                error_msg = f"GitHub API error / Empty response"
                self.metrics["errors"].append({
                    "type": "invalid_response",
                    "timestamp": datetime.now().isoformat(),
                    "message": error_msg
                })
                print(f"❌ {error_msg}")
                return "", False
            
            if verbose:
                print(f"📥 Received response ({len(response_text)} chars in {elapsed:.1f}s)")
            
            return response_text, True
            
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            self.metrics["errors"].append({
                "type": "unknown_error",
                "timestamp": datetime.now().isoformat(),
                "message": error_msg
            })
            print(f"❌ {error_msg}")
            return "", False
    
    def _detect_hallucination(self, 
                            response: str,
                            retrieved_chunks: List[Dict],
                            verbose: bool = False) -> Tuple[float, List[str]]:
        """
        STEP 13.9: Hallucination Detection
        
        Detect if response contains information not in retrieved chunks
        
        Args:
            response: LLM-generated response
            retrieved_chunks: Original retrieved chunks
            verbose: Print debug information
        
        Returns:
            Tuple of (confidence_score, potential_hallucinations)
        """
        potential_hallucinations = []
        
        # Extract all context text
        context_text = " ".join([chunk.get("content", "") for chunk in retrieved_chunks])
        context_lower = context_text.lower()
        
        # Split response into sentences
        sentences = re.split(r'[.!?]+', response)
        
        hallucination_patterns = []
        high_risk_phrases = [
            "I believe", "I think", "probably", "possibly",
            "might be", "could be", "likely to",
            "in my opinion", "I imagine", "perhaps"
        ]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check for high-risk hedging phrases
            for phrase in high_risk_phrases:
                if phrase.lower() in sentence.lower():
                    hallucination_patterns.append(f"Hedging phrase: '{phrase}'")
                    break
            
            # Check if main claims are in context
            # Simple heuristic: check key nouns
            words = sentence.split()
            if len(words) > 5:
                key_words = [w.lower() for w in words if len(w) > 4]
                content_coverage = sum(1 for w in key_words if w in context_lower)
                
                if content_coverage < len(key_words) * 0.3:  # Less than 30% match
                    hallucination_patterns.append(f"Low context coverage: {sentence[:50]}...")
        
        # Calculate confidence score
        confidence = 1.0 - (len(hallucination_patterns) * 0.1)
        confidence = max(0.0, min(1.0, confidence))  # Clamp to [0, 1]
        
        if verbose and hallucination_patterns:
            print(f"⚠️  Potential hallucinations detected ({len(hallucination_patterns)}):")
            for pattern in hallucination_patterns[:3]:  # Show first 3
                print(f"   - {pattern}")
        
        return confidence, hallucination_patterns
    
    def _post_process_response(self, 
                             response: str,
                             chunks: List[Dict],
                             confidence: float) -> str:
        """
        STEP 13.11: Post-Process Response
        
        - Clean up formatting
        - Remove unwanted phrases
        - Remove artifacts
        - Add confidence indicator if needed
        - Add citations
        - Format for readability
        
        Args:
            response: Raw LLM response
            chunks: Retrieved chunks
            confidence: Hallucination confidence score
        
        Returns:
            Post-processed response
        """
        # STEP 13.11: Remove Unwanted Phrases - COMPREHENSIVE FILTERING
        # These patterns catch ALL variations of unwanted disclaimers
        # Covers: "I don't have information about office location" in all forms
        unwanted_phrases = [
            # Main pattern: "I don't have specific information about [the] office location[s] [in our knowledge base]"
            r"[Ii]\s+don't\s+have\s+(?:specific\s+)?information\s+about\s+(?:the\s+)?office\s+locations?(?:\s+in\s+our\s+knowledge\s+base)?\.?\s*",
            # Pattern with entity: "I don't have ... about office locations for [ENTITY]"
            r"[Ii]\s+don't\s+have\s+(?:specific\s+)?information\s+about\s+office\s+locations?\s+for\s+[^.]+\.?\s*",
            # Broader pattern: any \"don't have ... office location\" statement
            r"[Ii]\s+don't\s+have\s+[^.]*?office\s+locations?[^.]*\.?\s*",
            # Note pattern: \"Note that mobile office locations...\"\n            r"Note\s+that\s+mobile\s+office\s+locations[^.]*\.?\s*",
            # For more info pattern\n            r"[Ff]or\s+more\s+information\s+about\s+office\s+locations[^.]*\.?\s*",
        ]
        
        for phrase_pattern in unwanted_phrases:
            response = re.sub(phrase_pattern, '', response, flags=re.IGNORECASE | re.MULTILINE)
        
        # Clean up any orphaned newlines left behind
        response = re.sub(r'\n\s*\n+', '\n\n', response)
        
        # STEP 13.11: Remove Artifacts
        response = response.rstrip()
        
        # Remove trailing incomplete sentences
        # (if generation was cut off)
        if response and not response[-1] in '.!?':
            # Check if last sentence is incomplete
            last_period = response.rfind('.')
            last_question = response.rfind('?')
            last_exclaim = response.rfind('!')
            last_punctuation = max(last_period, last_question, last_exclaim)
            
            if last_punctuation > len(response) * 0.8:  # If last sentence is short
                # Keep it, might be intentional
                pass
            elif last_punctuation > 0 and len(response) - last_punctuation > 50:
                # Remove trailing incomplete text
                response = response[:last_punctuation + 1]
        
        # Remove repeated phrases (common LLM artifact)
        lines = response.split('\n')
        cleaned_lines = []
        prev_line = None
        for line in lines:
            if line.strip() and line.strip() != prev_line:
                cleaned_lines.append(line)
                prev_line = line.strip()
        response = '\n'.join(cleaned_lines)
        
        # Remove multiple consecutive blank lines
        response = re.sub(r'\n{3,}', '\n\n', response)
        
        # Fix markdown formatting errors
        # Remove orphaned markdown
        response = re.sub(r'\*\*\s*\n', '', response)  # Orphaned bold
        response = re.sub(r'\[\[', '[', response)  # Double brackets
        response = re.sub(r'\]\]', ']', response)
        
        # STEP 13.11: Format for Readability
        # Ensure proper spacing after punctuation
        response = re.sub(r'([.!?])\s*([A-Z])', r'\1 \2', response)
        
        # STEP 13.11: Add Citations
        # If response mentions specific information, enhance with sources
        sources_text = self._extract_and_add_citations(response, chunks)
        if sources_text:
            response += sources_text
        
        # STEP 13.11: Validate Output
        # Check response isn't empty
        if not response.strip():
            response = "I encountered an error generating a response. Please try again."
        
        # Add confidence indicator if needed
        if confidence < 0.5:
            response = (f"⚠️ Low confidence response:\n\n{response}\n\n"
                       f"Note: I'm uncertain about this answer. "
                       f"Please verify with the website directly.")
        elif confidence < 0.7:
            response = (f"{response}\n\n"
                       f"Note: I'm moderately confident in this response.")
        
        return response
    
    def _extract_and_add_citations(self, response: str, chunks: List[Dict]) -> str:
        """
        STEP 13.11: Add Citations
        
        Extract key information from response and add citations
        if they come from retrieved chunks.
        
        Args:
            response: Generated response
            chunks: Retrieved chunks used for context
        
        Returns:
            Citation text to append
        """
        citation_urls = set()
        
        # Look for key phrases that should be cited
        if not chunks:
            return ""
        
        # Extract relevant information from chunks
        chunk_texts = [c.get("content", "") for c in chunks]
        chunk_urls = [c.get("page_url", "") for c in chunks]
        
        # Simple heuristic: if response contains chunk content, cite it
        for text, url in zip(chunk_texts, chunk_urls):
            # Check if major phrases from chunks appear in response
            phrases = [p.strip() for p in text.split('.') if len(p.strip()) > 20]
            for phrase in phrases[:3]:  # Check first 3 phrases
                # Clean for comparison
                clean_phrase = phrase.lower()[:50]
                if clean_phrase in response.lower():
                    citation_urls.add(url)
        
        # Format citations
        if citation_urls:
            citation_text = "\n\n**Sources:**\n"
            for url in sorted(citation_urls):
                citation_text += f"- {url}\n"
            return citation_text
        
        return ""
    
    def _cleanup_response(self, response: str) -> str:
        """
        OPTIMIZATION C+: Remove meta-commentary and technical language from LLM response
        
        Strips phrases that sound robotic or technical, ensuring professional tone.
        """
        import re
        
        # List of patterns to remove (meta-commentary)
        cleanup_patterns = [
            r"Based on (?:the )?(?:provided |given )?context,?\s*(?:I'll |I will )?(?:answer your question|provide|respond)?\.?\s*",
            r"I'll answer your question\.?\s*",
            r"According to (?:the )?(?:provided |given )?context,?\s*",
            r"Referring to (?:the )?(?:previous conversation )?context,?\s*",
            r"(?:From|Based on) (?:the )?WEBSITE KNOWLEDGE[\s:]*",
            r"(?:From|Based on) (?:the )?PREVIOUS CONVERSATION[\s:]*",
            r"Since you asked about.*?[,\.]\s*",
            r"I can provide (?:that )?information from.*?[,\.]\s*",
            r"However, I can.*?[,\.]\s*",
            r"The (?:provided|given) context (?:doesn't|does not) (?:contain|mention).*?[,\.]\s*",
            r"I don't have (?:that )?information in my knowledge base\.?\s*",
            r"The context (?:doesn't|does not) mention.*?[,\.]\s*",
            r"\[Source: [^\]]*\]",  # Remove source citations in brackets
            r"Sources?:\n[\s\S]*?(?=\n\n|$)",  # Remove source sections
        ]
        
        cleaned = response
        for pattern in cleanup_patterns:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
        
        # Clean up multiple spaces and newlines
        cleaned = re.sub(r'\n\n+', '\n\n', cleaned)  # Remove triple+ newlines
        cleaned = re.sub(r'  +', ' ', cleaned)  # Remove multiple spaces
        cleaned = cleaned.strip()
        
        return cleaned
    
    def generate_answer(self, 
                       user_query: str,
                       top_k: int = 5,
                       similarity_threshold: float = 0.3,
                       verbose: bool = False) -> Dict:
        """
        STEP 13.8: Complete Response Generation Workflow
        
        Full process:
        1. Receive user query [OK]
        2. Retrieve context using FAISS [OK]
        3. Format context [OK]
        4. Construct full prompt [OK]
        5. Send to Ollama [OK]
        6. Receive response [OK]
        7. Post-process response [OK]
        8. Return to user [OK]
        
        OPTIMIZATION C: Dynamic context limiting
        - Contact queries: 1 chunk
        - Product queries: 3 chunks
        - Other queries: 5 chunks
        
        STEP 13.15: Quality Monitoring
        - Track metrics for all queries
        - Monitor performance
        - Track errors
        
        Args:
            user_query: User's question
            top_k: Number of chunks to retrieve
            similarity_threshold: Minimum similarity score
            verbose: Print debug information
        
        Returns:
            Dictionary with:
            - answer: Generated response
            - retrieved_chunks: Chunks used for context
            - sources: List of source pages
            - confidence: Hallucination confidence score
            - timestamp: When answer was generated
            - generation_time: Time to generate response
        """
        # OPTIMIZATION C: Adjust top_k based on query type
        query_type = self._classify_query(user_query)
        
        # NEW: Query Decomposition for compound queries (STEPS 1-4)
        # Step 1: Detect if compound
        decomposed = self.query_decomposer.decompose(user_query, verbose=verbose)
        
        if decomposed.is_compound and self.query_decomposer.should_retrieve_separately(decomposed):
            # Step 2: Decomposed by LLM
            # Step 3: Retrieve for each sub-query separately
            # Step 4: Merge all retrieved chunks
            
            if verbose:
                print(f"\n{'='*80}")
                print(f"🤖 COMPOUND QUERY DECOMPOSITION")
                print(f"{'='*80}")
                print(f"Original Query: {user_query}")
                print(f"Decomposed into {len(decomposed.sub_queries)} independent sub-queries:")
                for i, sub_q in enumerate(decomposed.sub_queries, 1):
                    print(f"  [{i}] {sub_q}")
                print()
            
            all_retrieved_results = []
            seen_chunks = set()  # Step 4: Track duplicates
            
            # Step 3: Retrieve for each sub-query
            for idx, sub_query in enumerate(decomposed.sub_queries, 1):
                if verbose:
                    print(f"[SUB-QUERY {idx}] Retrieving chunks for: {sub_query}")
                
                sub_results = self.search_engine.search(
                    sub_query,
                    top_k=5,  # Get top 5 for each sub-query to maximize coverage
                    threshold=similarity_threshold
                )
                
                retrieved_count = 0
                for result in sub_results:
                    chunk_id = result.get('chunk_id', '')
                    if chunk_id not in seen_chunks:
                        all_retrieved_results.append(result)
                        seen_chunks.add(chunk_id)
                        retrieved_count += 1
                        if verbose:
                            print(f"    ✓ {result.get('section', 'N/A')} (score: {result.get('similarity', 0):.3f})")
                
                if verbose:
                    print(f"  Total new chunks: {retrieved_count}\n")
            
            retrieved_results = all_retrieved_results
            
            if verbose:
                print(f"[MERGED] Total unique chunks after merging: {len(retrieved_results)}\n")
        else:
            # Single query - use standard retrieval
            if query_type == 'contact':
                top_k = 2  # Contact queries need at least 2 chunks (address + phone)
            elif query_type == 'product':
                top_k = 3  # Product queries benefit from 3 chunks
            # else: use default top_k (5)
            
            retrieved_results = self.search_engine.search(
                user_query,
                top_k=top_k,
                threshold=similarity_threshold
            )
        
        # STEP 13.15: Start timing for metrics
        start_time = time.time()
        self.metrics["total_queries"] += 1
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"🤖 RAG CHATBOT - GENERATING ANSWER")
            print(f"{'='*80}")
            print(f"Query Type: {query_type}")
            print(f"Query: {user_query}")
            print(f"Total Chunks Retrieved: {len(retrieved_results)}\n")
        
        # Step 5: Answer with merged context
        # Convert search results to chunk format
        retrieved_chunks = []
        similarities = []
        for result in retrieved_results:
            chunk = {
                'chunk_id': result.get('chunk_id', ''),
                'page_url': result.get('page_url', ''),
                'page_title': result.get('page_title', ''),
                'section_heading': result.get('section', ''),
                'content': result.get('text', ''),
                'token_count': result.get('tokens', 0)
            }
            retrieved_chunks.append(chunk)
            similarities.append(result.get('similarity', 0.0))
        
        if verbose:
            print(f"[OK] Formatted {len(retrieved_chunks)} chunks for LLM context\n")
        
        # STEP 13.8 Part 3: Format context
        if verbose:
            print("\nStep 2/7: Formatting context...")
        
        # STEP 13.8 Part 4: Construct full prompt
        if verbose:
            print("Step 3/7: Constructing prompt...")
        
        prompt = self._construct_prompt(user_query, retrieved_chunks)
        
        if verbose:
            print(f"[OK] Prompt constructed ({len(prompt)} chars)")
        
        # STEP 13.8 Part 5: Send to Ollama
        if verbose:
            print("\nStep 4/7: Querying LLM...")
        
        response, usage = self._query_ollama(prompt, verbose=verbose)
        
        if not success:
            # STEP 13.12: Handle error gracefully
            self.metrics["failed_queries"] += 1
            elapsed = time.time() - start_time
            return {
                "answer": "I encountered an error while generating a response. Please try again.",
                "retrieved_chunks": retrieved_chunks,
                "sources": list(set([c.get("page_url", "") for c in retrieved_chunks])),
                "confidence": 0.0,
                "num_chunks_used": len(retrieved_chunks),
                "error": "LLM query failed",
                "timestamp": datetime.now().isoformat(),
                "generation_time": elapsed
            }
        
        # STEP 13.8 Part 6: Already received response
        if verbose:
            print(f"[OK] Response generated ({len(response)} chars)")
        
        # STEP 13.9: Detect hallucinations
        if verbose:
            print("\nStep 5/7: Detecting hallucinations...")
        
        confidence, hallucinations = self._detect_hallucination(
            response,
            retrieved_chunks,
            verbose=verbose
        )
        
        # STEP 13.15: Track hallucination metrics
        if confidence < 0.7:
            self.metrics["hallucination_count"] += 1
        if confidence < 0.5:
            self.metrics["low_confidence_count"] += 1
        
        if verbose:
            print(f"[OK] Confidence score: {confidence:.2f}")
        
        # STEP 13.8 Part 7: Post-process response
        if verbose:
            print("\nStep 6/7: Post-processing response...")
        
        processed_response = self._post_process_response(
            response,
            retrieved_chunks,
            confidence
        )
        
        # OPTIMIZATION C+: Clean up meta-commentary and technical language
        processed_response = self._cleanup_response(processed_response)
        
        if verbose:
            print(f"[OK] Response post-processed and cleaned")
        
        # Extract unique sources
        sources = list(set([c.get("page_url", "") for c in retrieved_chunks]))
        sources.sort()
        
        # Log to conversation history
        self.conversation_history.append({
            "timestamp": datetime.now().isoformat(),
            "query": user_query,
            "answer": processed_response,
            "confidence": confidence
        })
        
        # STEP 13.15: Track successful query metrics
        elapsed = time.time() - start_time
        self.metrics["successful_queries"] += 1
        self.metrics["total_response_time"] += elapsed
        self.metrics["total_generation_time"] += (elapsed - (len(retrieved_chunks) * 0.01))  # Estimate
        
        # Track response for analysis
        self.metrics["responses"].append({
            "timestamp": datetime.now().isoformat(),
            "query": user_query,
            "confidence": confidence,
            "response_time": elapsed,
            "chunks_used": len(retrieved_chunks)
        })
        
        if verbose:
            print(f"\nStep 7/7: Preparing response...")
            print(f"[OK] Query Type: {query_type}")
            print(f"[OK] Sources: {', '.join(sources)}")
            print(f"[OK] Confidence: {confidence:.2f}")
            print(f"{'='*60}\n")
        
        # OPTIMIZATION C: Return structured response with query type
        return {
            "answer": processed_response,
            "query_type": query_type,
            "retrieved_chunks": retrieved_chunks,
            "sources": sources,
            "confidence": confidence,
            "num_chunks_used": len(retrieved_chunks),
            "timestamp": datetime.now().isoformat(),
            "generation_time": elapsed
        }
    
    def get_quality_metrics(self) -> Dict:
        """
        STEP 13.15: Quality Monitoring
        
        Get comprehensive quality metrics for monitoring chatbot performance
        
        Returns:
            Dictionary with:
            - Total queries
            - Success rate
            - Average response time
            - Hallucination rate
            - Low confidence rate
            - Error breakdown
        """
        total = self.metrics["total_queries"]
        successful = self.metrics["successful_queries"]
        failed = self.metrics["failed_queries"]
        
        if total == 0:
            return {
                "status": "No data",
                "total_queries": 0
            }
        
        success_rate = (successful / total) * 100 if total > 0 else 0
        avg_response_time = self.metrics["total_response_time"] / successful if successful > 0 else 0
        hallucination_rate = (self.metrics["hallucination_count"] / total) * 100 if total > 0 else 0
        low_confidence_rate = (self.metrics["low_confidence_count"] / total) * 100 if total > 0 else 0
        
        # Error breakdown
        error_types = {}
        for error in self.metrics["errors"]:
            err_type = error.get("type", "unknown")
            error_types[err_type] = error_types.get(err_type, 0) + 1
        
        return {
            "total_queries": total,
            "successful_queries": successful,
            "failed_queries": failed,
            "success_rate": f"{success_rate:.1f}%",
            "average_response_time": f"{avg_response_time:.2f}s",
            "hallucination_rate": f"{hallucination_rate:.1f}%",
            "low_confidence_rate": f"{low_confidence_rate:.1f}%",
            "error_breakdown": error_types,
            "timestamp": datetime.now().isoformat()
        }
    
    def generate_answer_with_context(self, 
                                    user_query: str,
                                    context: str,
                                    verbose: bool = False) -> Dict:
        """
        New method to generate answer using explicitly provided context (merged from Global + Session)
        
        OPTIMIZATION C+: Uses dynamic prompts based on query type
        """
        start_time = time.time()
        self.metrics["total_queries"] += 1
        
        # OPTIMIZATION C+: Use dynamic prompt based on query type
        query_type = self._classify_query(user_query)
        system_prompt = self._build_dynamic_system_prompt(user_query, query_type)
        full_prompt = f"{system_prompt}\n\n{context}\n\nUSER QUESTION: {user_query}\n\nANSWER:"
        
        response, usage = self._query_ollama(full_prompt, verbose=verbose)
        
        if not success:
            return {
                "answer": "I encountered an error while generating a response. Please try again.",
                "sources": [],
                "confidence": 0.0,
                "timestamp": datetime.now().isoformat(),
                "generation_time": time.time() - start_time
            }
        
        # Hallucination detection now uses the merged context string
        # We wrap the context into a dummy chunk for the detector
        dummy_chunks = [{"content": context}]
        confidence, _ = self._detect_hallucination(response, dummy_chunks, verbose=verbose)
        processed_response = self._post_process_response(response, dummy_chunks, confidence)
        
        # OPTIMIZATION C+: Clean up meta-commentary from response
        processed_response = self._cleanup_response(processed_response)
        
        # Extract sources from context string if possible
        sources = re.findall(r'\[Source: ([^\]]+)\]', context)
        sources = list(set(sources))
        
        return {
            "answer": processed_response,
            "sources": sources,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
            "generation_time": time.time() - start_time
        }
    
    def print_quality_report(self):
        """
        STEP 13.15: Quality Monitoring
        
        Print a formatted quality report
        """
        metrics = self.get_quality_metrics()
        
        print("\n" + "="*70)
        print("STEP 13.15: QUALITY MONITORING REPORT")
        print("="*70)
        
        if metrics.get("total_queries", 0) == 0:
            print("No data available - run some queries first")
            return
        
        print(f"\nQuery Statistics:")
        print(f"  Total Queries: {metrics['total_queries']}")
        print(f"  Successful: {metrics['successful_queries']}")
        print(f"  Failed: {metrics['failed_queries']}")
        print(f"  Success Rate: {metrics['success_rate']}")
        
        print(f"\nPerformance Metrics:")
        print(f"  Average Response Time: {metrics['average_response_time']}")
        
        print(f"\nQuality Metrics:")
        print(f"  Hallucination Rate: {metrics['hallucination_rate']}")
        print(f"  Low Confidence Rate: {metrics['low_confidence_rate']}")
        
        if metrics['error_breakdown']:
            print(f"\nError Breakdown:")
            for error_type, count in sorted(metrics['error_breakdown'].items()):
                print(f"  {error_type}: {count}")
        
        print("\n" + "="*70)
    
    def save_conversation(self, filepath: str = "data/scraped/conversation_log.json"):
        """Save conversation history to file"""
        with open(filepath, 'w') as f:
            json.dump(self.conversation_history, f, indent=2)
        print(f"[OK] Conversation saved to {filepath}")
    
    def save_quality_metrics(self, filepath: str = "data/scraped/quality_metrics.json"):
        """
        STEP 13.15: Save quality metrics to file
        """
        metrics = self.get_quality_metrics()
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"[OK] Quality metrics saved to {filepath}")


def main():
    """Test the RAG Chatbot"""
    print("\n" + "="*60)
    print("STEP 13: RAG CHATBOT INITIALIZATION")
    print("="*60 + "\n")
    
    # Initialize chatbot
    try:
        chatbot = RAGChatbot()
    except Exception as e:
        print(f"❌ Failed to initialize chatbot: {str(e)}")
        return
    
    # Check Ollama availability
    print("\nChecking Ollama availability...")
    if not chatbot._check_ollama_availability():
        print("❌ Ollama not available!")
        print("Make sure to run: ollama serve")
        return
    
    print("[OK] Ollama is running with LLaMA 3.1 8B model")
    
    # Test with sample queries
    test_queries = [
        "What services does Cybersecurity Umbrella provide?",
        "Tell me about the 24/7 SOC",
        "What are the core services?",
    ]
    
    print("\n" + "="*60)
    print("SAMPLE QUERIES")
    print("="*60)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'─'*60}")
        print(f"Query {i}/{len(test_queries)}: {query}")
        print(f"{'─'*60}")
        
        result = chatbot.generate_answer(query, verbose=True)
        
        print(f"\n📝 Answer:")
        print(result["answer"])
        print(f"\n📊 Metadata:")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  Chunks used: {result['num_chunks_used']}")
        print(f"  Sources: {', '.join(result['sources'])}")
    
    # Save conversation
    chatbot.save_conversation()
    
    print("\n" + "="*60)
    print("✅ RAG CHATBOT OPERATIONAL")
    print("="*60)


if __name__ == "__main__":
    main()
