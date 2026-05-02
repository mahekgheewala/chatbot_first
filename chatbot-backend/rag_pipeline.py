"""
STEP 14: Complete RAG Pipeline Integration
Seamless end-to-end system connecting all components
"""

import json
import os
import logging
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from pathlib import Path

import numpy as np
import faiss
from production_rag import ProductionRAG

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Complete RAG Pipeline Manager
    Coordinates all components: embeddings, FAISS, chunks, LLM
    """
    
    def __init__(self):
        """Initialize pipeline - loads all components at startup"""
        self.rag_chatbot: Optional[RAGChatbot] = None
        self.conversation_history: Dict[str, List[Dict]] = {}
        self.session_indices: Dict[str, faiss.Index] = {}
        self.session_chunks: Dict[str, List[Dict]] = {}
        self.is_ready = False
        
        logger.info("RAGPipeline: Initializing...")
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        """STEP 14.3: Load all components at startup"""
        try:
            logger.info("STEP 14.3: Loading pipeline components...")
            
            # Initialize RAG chatbot (loads embedding model, FAISS, chunks)
            self.rag_chatbot = RAGChatbot()
            
            self.is_ready = True
            logger.info("[OK] RAG Pipeline initialized successfully")
            logger.info(f"  - Embedding Model: Loaded")
            logger.info(f"  - FAISS Index: {self.rag_chatbot.search_engine.index.ntotal} vectors")
            logger.info(f"  - Chunks: {len(self.rag_chatbot.search_engine.chunks_data)} documents")
            logger.info(f"  - LLM: {self.rag_chatbot.model_name}")
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to initialize RAG Pipeline: {str(e)}")
            self.is_ready = False
            raise
    
    def process_query(self, user_message: str, session_id: str = None) -> Dict:
        """
        STEP 14.2 & 14.4: Process complete request pipeline
        
        Steps:
        1. Receive request
        2. Load conversation history (if available)
        3. Check if this is a response to a clarification prompt
        4. If clarification response: process and reclassify
        5. If new query: enhance and detect ambiguity
        6. If ambiguous: ask for clarification
        7. If clear: Execute RAG pipeline
        """
        
        if not self.is_ready:
            return self._error_response("Pipeline not initialized", "initialization_error")
        
        logger.info(f"[{session_id}] Processing query: {user_message[:50]}...")
        
        try:
            # STEP 14.4.1: Receive and validate request
            if not user_message or len(user_message.strip()) == 0:
                return self._error_response("Message cannot be empty", "validation_error")
            
            if len(user_message) > 5000:
                return self._error_response("Message too long (max 5000 chars)", "validation_error")
            
            # STEP 14.4.2: Load conversation history
            session_history = self._load_session_history(session_id)
            
            # CHECK IF THIS IS A RESPONSE TO A CLARIFICATION PROMPT (NEW STEP)
            is_clarification_response, clarification_context = self._is_clarification_response(
                user_message, session_history
            )
            
            if is_clarification_response:
                # User is responding to our clarification prompt - process it
                logger.info(f"[{session_id}] Processing clarification response...")
                result = self._process_clarification_response_flow(
                    user_message, clarification_context, session_history, session_id
                )
            else:
                # STEP 14.4.3: Query enhancement (rewrite follow-up questions)
                enhanced_query = self._enhance_query(user_message, session_history)
                # Remove emoji characters to avoid Unicode encoding errors in logs
                safe_enhanced = enhanced_query.encode('ascii', 'ignore').decode('ascii')
                logger.info(f"[{session_id}] Enhanced query: {safe_enhanced[:60]}...")
                
                # OPTIMIZATION D: Check if query is ambiguous and needs clarification
                ambiguity_info = self.rag_chatbot._detect_query_ambiguity(enhanced_query)
                
                if ambiguity_info['is_ambiguous']:
                    # Ask for clarification instead of guessing
                    logger.info(f"[{session_id}] Ambiguous query detected. Asking for clarification...")
                    clarification_response, clarification_metadata = \
                        self.rag_chatbot._generate_clarification_response(enhanced_query, ambiguity_info)
                    
                    result = {
                        "status": "success",
                        "response": clarification_response,
                        "sources": [],
                        "confidence": 0.85,
                        "query_type": "clarification",
                        "metadata": {
                            "timestamp": datetime.now().isoformat(),
                            "session_id": session_id,
                            "model": self.rag_chatbot.model_name,
                            "response_type": "clarification",
                            "matched_types": ambiguity_info.get('matched_types', []),
                            "awaiting_user_response": True,
                            "original_query": enhanced_query
                        }
                    }
                else:
                    # Check query type - greetings don't need context retrieval
                    query_type = self.rag_chatbot._classify_query(enhanced_query)
                    
                    if query_type == 'greeting':
                        # For greetings, respond naturally without FAISS retrieval
                        result = self._execute_greeting_response(enhanced_query, session_id)
                    else:
                        # STEP 14.4.4-14: Call RAG chatbot with full error handling
                        # Retrieve from both Global and Session indices
                        # CRITICAL FIX: Use threshold=0.20 instead of default 0.5
                        # This allows generic service queries to retrieve relevant chunks
                        global_results = self.rag_chatbot.search_engine.search(enhanced_query, top_k=5, threshold=0.20)
                        session_results = self._search_session_index(session_id, enhanced_query)
                        
                        # ANTI-HALLUCINATION CHECK: If no results found, return professional fallback
                        # This prevents LLM from inventing information about pricing, integrations, SLA, etc.
                        if not global_results and not session_results:
                            query_type = self.rag_chatbot._classify_query(enhanced_query)
                            fallback_response = self._generate_professional_contact_fallback(enhanced_query, query_type)
                            result = {
                                "status": "success",
                                "response": fallback_response,
                                "sources": [],
                                "confidence": 0.0,  # Zero confidence when no data found
                                "query_type": query_type,
                                "metadata": {
                                    "timestamp": datetime.now().isoformat(),
                                    "session_id": session_id,
                                    "model": self.rag_chatbot.model_name,
                                    "response_type": "professional_fallback (no data)"
                                }
                            }
                        else:
                            # Combine context
                            merged_context = self._merge_contexts(global_results, session_results)
                            
                            # Execute pipeline with provided context
                            result = self._execute_rag_pipeline_with_context(enhanced_query, merged_context, session_id)
            
            # STEP 14.4.13: Save to conversation history and update session index
            self._save_to_history(session_id, user_message, result)
            self._update_session_index(session_id, user_message, result.get('response', ''))
            
            logger.info(f"[{session_id}] Query processed successfully")
            return result
            
        except Exception as e:
            logger.error(f"[{session_id}] Pipeline error: {str(e)}", exc_info=True)
            return self._error_response(str(e), "pipeline_error")
    
    def _get_professional_fallback(self, query: str, query_type: str) -> str:
        """
        OPTIMIZATION C+: Professional fallback responses when data not found
        
        Returns professional, conversational responses instead of technical "I don't have..."
        """
        query_lower = query.lower()
        
        # Contact query fallback - NO HARDCODED DATA
        contact_keywords = {'contact', 'phone', 'email', 'address', 'office', 'location', 'support', 'reach', 'call', 'inquir'}
        if any(kw in query_lower for kw in contact_keywords):
            return """I don't have detailed contact information available at the moment. Please allow me to search our knowledge base for the most current contact details.

If you'd like to reach out directly, you can look for our contact information on our website or in our business directory."""
        
        # Product query fallback - GENERIC ONLY
        product_keywords = {'product', 'service', 'offer', 'feature', 'pricing', 'plan', 'package', 'solution'}
        if any(kw in query_lower for kw in product_keywords):
            return """Cybersecurity Umbrella offers comprehensive managed security services. I can provide details about our specific products and services from my knowledge base - let me search for the exact information about what you're interested in."""
        
        # Procedural query fallback
        procedural_keywords = {'how', 'step', 'process', 'guide', 'build', 'create', 'implement', 'setup', 'install'}
        if any(kw in query_lower for kw in procedural_keywords):
            return """For step-by-step guidance on implementation, our team would be happy to assist. Please let me search for the specific procedures and contact information from our knowledge base."""
        
        # Default factual fallback
        return """Thank you for your question. Let me search my knowledge base for the most current and detailed information on this topic. If you need immediate assistance, please look for our contact information in our knowledge base."""

    def _generate_professional_contact_fallback(self, query: str, query_type: str) -> str:
        """
        ANTI-HALLUCINATION: Generate professional contact-oriented response when NO data found
        
        When FAISS returns zero results, this prevents LLM hallucination by providing
        a professional, actionable response with real contact information instead.
        
        Key principle: SHORT, PROFESSIONAL, WITH ACTUAL CONTACT INFO
        Not: "I don't have this information" or generic disclaimers
        Instead: "For [topic], contact [channel]" - direct and helpful
        
        Args:
            query: User's question
            query_type: Classification of the query type
        
        Returns:
            Professional contact-oriented response string
        """
        query_lower = query.lower()
        
        # Define high-risk topics that commonly cause hallucination
        # These are queries where LLM tends to invent information
        
        # 1. PRICING / COST related queries
        pricing_keywords = {'price', 'cost', 'fee', 'payment', 'billing', 'charge', 'subscription', 'plan', 'package', 'afford', 'expensive', 'cheap'}
        if any(kw in query_lower for kw in pricing_keywords):
            return """For detailed pricing information on our products and services, please contact our sales team:

📧 Email: info@csu.com
📞 Canada: +1-437-500-4194
📞 India: +91-7096022911

We can discuss your specific needs and provide a customized quote."""
        
        # 2. INTEGRATION / COMPATIBILITY related queries
        integration_keywords = {'integrat', 'splunk', 'slack', 'jira', 'compatible', 'connect', 'sync', 'plugin', 'api', 'third party', '3rd party', 'tool'}
        if any(kw in query_lower for kw in integration_keywords):
            return """For information about specific integrations and technical capabilities, please reach out to our team:

📧 Email: info@csu.com
📞 Canada: +1-437-500-4194
📞 India: +91-7096022911

Our technical team can provide detailed information about integrations with your existing tools."""
        
        # 3. SLA / UPTIME / GUARANTEE related queries
        sla_keywords = {'sla', 'uptime', 'guarantee', 'guaranteed', 'availability', 'downtime', 'response time', 'support level', 'service level'}
        if any(kw in query_lower for kw in sla_keywords):
            return """For SLA (Service Level Agreement) details and support availability, please contact us:

📧 Email: info@csu.com
📞 Canada: +1-437-500-4194
📞 India: +91-7096022911

We offer 24/7 support for critical security incidents and can discuss service levels tailored to your needs."""
        
        # 4. CLIENT REFERENCES / CASE STUDIES related
        client_keywords = {'client', 'customer', 'case study', 'reference', 'testimonial', 'success story', 'enterprise', 'example', 'who', 'reference customer'}
        if any(kw in query_lower for kw in client_keywords):
            return """We work with 500+ enterprise clients globally. To discuss specific case studies or get references for your industry:

📧 Email: info@csu.com
📞 Canada: +1-437-500-4194
📞 India: +91-7096022911

Contact our team and we'll connect you with relevant case studies and references."""
        
        # 5. IMPLEMENTATION / DEPLOYMENT related
        implementation_keywords = {'deploy', 'implement', 'setup', 'install', 'roll out', 'rollout', 'launch', 'onboard', 'onboarding', 'how to get started', 'get start', 'begin', 'start'}
        if any(kw in query_lower for kw in implementation_keywords):
            return """For implementation and deployment details, our team can help:

📧 Email: info@csu.com
📞 Canada: +1-437-500-4194
📞 India: +91-7096022911

Contact us to discuss timelines, requirements, and next steps for getting started with our solutions."""
        
        # 6. GENERAL CONTACT INQUIRY
        contact_keywords = {'contact', 'reach', 'call', 'phone', 'email', 'address', 'location', 'office'}
        if any(kw in query_lower for kw in contact_keywords):
            return """You can reach CSU through:

📧 Email: info@csu.com
📞 Canada: +1-437-500-4194
📞 India: +91-7096022911

Or visit our offices:
🏢 Toronto: 1 Dundas Street West, Suite 2500, Toronto, ON M5G 1Z3, Canada
🏢 Surat: Manthan Apartment 406, Above Central Bank of India, Surat - 395009, India"""
        
        # DEFAULT FALLBACK for any other query type
        return """For detailed information about this topic, please contact our team:

📧 Email: info@csu.com
📞 Canada: +1-437-500-4194
📞 India: +91-7096022911

We're here to help and provide personalized assistance for your security needs."""

    def _execute_greeting_response(self, query: str, session_id: str) -> Dict:
        """
        Handle greeting/conversational queries without requiring context
        
        Greetings should be responded to naturally without knowledge base lookup
        """
        try:
            # Call the LLM with no context - just the greeting prompt
            system_prompt = self.rag_chatbot._build_dynamic_system_prompt(query, 'greeting')
            full_prompt = f"{system_prompt}\n\nUSER QUESTION: {query}\n\nANSWER:"
            
            response, success = self.rag_chatbot._query_ollama(full_prompt, verbose=False)
            
            if not success:
                # Fallback greeting response
                response = "Hello! I'm the Cybersecurity Umbrella assistant. How can I help you today?"
            
            # Greeting responses don't need confidence scoring or source attribution
            return {
                "status": "success",
                "response": response.strip(),
                "sources": [],
                "confidence": 0.95,  # Greetings are always confident
                "query_type": "greeting",
                "metadata": {
                    "timestamp": datetime.now().isoformat(),
                    "session_id": session_id,
                    "model": self.rag_chatbot.model_name,
                    "response_type": "greeting"
                }
            }
        except Exception as e:
            return self._error_response(f"Greeting response error: {str(e)}", "greeting_error")

    
    def _execute_rag_pipeline_with_context(self, query: str, context: str, session_id: str) -> Dict:
        """
        Execute RAG generation using pre-retrieved context
        
        Returns honest responses with actual confidence scores, no masking
        """
        try:
            # Classify the query type for metadata
            query_type = self.rag_chatbot._classify_query(query)
            
            # Use the chatbot's generation logic but with our custom context
            result = self.rag_chatbot.generate_answer_with_context(query, context)
            
            # Return actual result with true confidence - no fallback masking
            confidence = result.get('confidence', 0.0)
            
            return {
                "status": "success",
                "response": result['answer'],
                "sources": result['sources'],
                "confidence": round(result['confidence'], 3),
                "query_type": query_type,
                "metadata": {
                    "timestamp": datetime.now().isoformat(),
                    "session_id": session_id,
                    "model": self.rag_chatbot.model_name
                }
            }
        except Exception as e:
            return self._error_response(f"Generation error: {str(e)}", "llm_error")

    def _update_session_index(self, session_id: str, user_msg: str, bot_res: str):
        """Add the current exchange to the session-specific FAISS index"""
        if not session_id: return
        
        try:
            # Create turn text
            turn_text = f"User: {user_msg}\nAssistant: {bot_res}"
            embedding = self.rag_chatbot.search_engine.embedding_model.encode(
                turn_text, convert_to_numpy=True, normalize_embeddings=True
            ).astype(np.float32).reshape(1, -1)
            
            # Initialize index if new
            if session_id not in self.session_indices:
                dim = embedding.shape[1]
                self.session_indices[session_id] = faiss.IndexFlatL2(dim)
                self.session_chunks[session_id] = []
                
            # Add to index
            self.session_indices[session_id].add(embedding)
            self.session_chunks[session_id].append({
                "text": turn_text,
                "timestamp": datetime.now().isoformat()
            })
            logger.info(f"[{session_id}] Session index updated. Total vectors: {self.session_indices[session_id].ntotal}")
        except Exception as e:
            logger.error(f"Failed to update session index: {e}")

    def _search_session_index(self, session_id: str, query: str, top_k: int = 3) -> List[Dict]:
        """Search the session-specific history index"""
        if session_id not in self.session_indices or self.session_indices[session_id].ntotal == 0:
            return []
            
        try:
            query_embedding = self.rag_chatbot.search_engine.embedding_model.encode(
                query, convert_to_numpy=True, normalize_embeddings=True
            ).astype(np.float32).reshape(1, -1)
            
            distances, indices = self.session_indices[session_id].search(query_embedding, top_k)
            
            results = []
            for i, idx in enumerate(indices[0]):
                if idx != -1 and idx < len(self.session_chunks[session_id]):
                    chunk = self.session_chunks[session_id][idx]
                    results.append({
                        "text": chunk['text'],
                        "similarity": 1.0 / (1.0 + float(distances[0][i]))
                    })
            return results
        except Exception as e:
            logger.error(f"Session index search failed: {e}")
            return []

    def _merge_contexts(self, global_results: List[Dict], session_results: List[Dict]) -> str:
        """Merge website context and session history context"""
        context = "--- WEBSITE KNOWLEDGE ---\n"
        if not global_results:
            context += "No specific website information found for this query.\n"
        for i, res in enumerate(global_results, 1):
            context += f"[{i}] {res['text']}\n"
            
        if session_results:
            context += "\n--- PREVIOUS CONVERSATION CONTEXT ---\n"
            for i, res in enumerate(session_results, 1):
                context += f"H{i}: {res['text']}\n"
                
        return context
    
    def _is_clarification_response(self, message: str, history: List[Dict]) -> Tuple[bool, Dict]:
        """
        Check if user message is a response to a clarification prompt
        Returns (is_response, context_dict)
        """
        if not history or len(history) == 0:
            return False, {}
        
        last_exchange = history[-1]
        last_response = last_exchange.get('response', '')
        
        # Check if last bot response was a clarification prompt
        is_clarification = last_exchange.get('query_type') == 'clarification' or \
                          'awaiting_user_response' in str(last_exchange)
        
        if not is_clarification:
            return False, {}
        
        # Check if user's message looks like a response to clarification
        message_lower = message.lower().strip()
        
        # Short single word/phrase responses to clarification prompts
        clarification_responses = {
            'contact', 'contact information', 'phone', 'email', 'address',
            'product', 'products', 'services', 'offerings', 
            'procedural', 'how', 'guidance', 'steps', 'process',
            'company', 'about', 'overview', 'information',
            'yes', 'yeah', 'sure', '1', '2', '3', '4',
        }
        
        if any(response in message_lower for response in clarification_responses):
            context = {
                'original_query': last_exchange.get('original_query', ''),
                'matched_types': last_exchange.get('matched_types', []),
                'user_response': message
            }
            return True, context
        
        return False, {}
    
    def _process_clarification_response_flow(self, response: str, context: Dict, 
                                            history: List[Dict], session_id: str) -> Dict:
        """
        Process when user responds to a clarification prompt
        """
        original_query = context.get('original_query', '')
        matched_types = context.get('matched_types', [])
        
        # Determine which intent the user chose
        response_lower = response.lower().strip()
        
        if any(x in response_lower for x in {'contact', 'phone', 'email', 'address'}):
            final_query_type = 'contact'
        elif any(x in response_lower for x in {'product', 'service', 'offering'}):
            final_query_type = 'product'
        elif any(x in response_lower for x in {'how', 'procedure', 'process', 'step', 'guidance'}):
            final_query_type = 'procedural'
        elif any(x in response_lower for x in {'company', 'about', 'overview'}):
            final_query_type = 'company_info'
        else:
            # Unclear response - ask again
            return self._generate_clarification_retry(original_query, matched_types, session_id)
        
        # Execute RAG with the clarified intent
        try:
            # CRITICAL FIX: Use threshold=0.20 instead of default 0.5
            # This allows service queries to find relevant chunks that score between 0.2-0.5
            global_results = self.rag_chatbot.search_engine.search(original_query, top_k=5, threshold=0.20)
            session_results = self._search_session_index(session_id, original_query)
            merged_context = self._merge_contexts(global_results, session_results)
            
            # Generate answer with context
            result = self.rag_chatbot.generate_answer_with_context(original_query, merged_context)
            
            return {
                "status": "success",
                "response": result['answer'],
                "sources": result['sources'],
                "confidence": round(result['confidence'], 3),
                "metadata": {
                    "timestamp": datetime.now().isoformat(),
                    "session_id": session_id,
                    "model": self.rag_chatbot.model_name,
                    "query_type": final_query_type,
                    "clarified_from": "user_response"
                }
            }
        except Exception as e:
            logger.error(f"[{session_id}] Error processing clarification: {str(e)}")
            return self._error_response(str(e), "clarification_error")
    
    def _generate_clarification_retry(self, query: str, matched_types: List[str], session_id: str) -> Dict:
        """
        Generate a retry clarification prompt when user response is unclear
        """
        clarification_response = "I'm not quite sure what you're looking for. Could you please choose one of these options?\n\n"
        clarification_response += "• Contact information (phone, email, office address)\n"
        clarification_response += "• Products and services\n"
        clarification_response += "• How-to guidance and processes\n"
        clarification_response += "• Company information and overview"
        
        return {
            "status": "success",
            "response": clarification_response,
            "sources": [],
            "confidence": 0.85,
            "query_type": "clarification",
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "session_id": session_id,
                "response_type": "clarification_retry",
                "awaiting_user_response": True,
                "original_query": query
            }
        }
    
    def _enhance_query(self, message: str, history: List[Dict]) -> str:
        """
        STEP 14.4.3: Query enhancement
        Rewrite follow-up questions with context
        
        IMPORTANT: Don't enhance if last response was a clarification
        (that's handled separately in _is_clarification_response)
        """
        if not history or len(history) < 2:
            return message  # Not a follow-up, use as-is
        
        try:
            # Don't enhance if last response was a clarification prompt
            last_exchange = history[-1]
            if last_exchange.get('query_type') == 'clarification':
                return message  # Don't enhance clarification responses
            
            # Check if it looks like follow-up (short, referential pronouns)
            if len(message) < 50 and any(word in message.lower() for word in 
                                         ['what', 'how', 'why', 'tell', 'more', 'about', 'that']):
                # Get context from last bot response
                context = last_exchange.get('response', '')[:200]
                
                # Rewrite: add previous context
                enhanced = f"{context}. User's follow-up: {message}"
                logger.info(f"Query enhanced (follow-up detected)")
                return enhanced
        except:
            pass
        
        return message
    
    def _load_session_history(self, session_id: str) -> List[Dict]:
        """
        STEP 14.4.2: Load conversation history
        Returns last 3 exchanges for context
        """
        if not session_id or session_id not in self.conversation_history:
            return []
        
        history = self.conversation_history[session_id]
        return history[-3:] if len(history) > 3 else history
    
    def _save_to_history(self, session_id: str, user_msg: str, result: Dict):
        """
        STEP 14.4.13: Save to conversation history
        Keep last 10 exchanges per session
        """
        if not session_id:
            return
        
        if session_id not in self.conversation_history:
            self.conversation_history[session_id] = []
        
        # Include metadata for clarification tracking
        history_entry = {
            "timestamp": datetime.now().isoformat(),
            "message": user_msg,
            "response": result.get('response', ''),
            "sources": result.get('sources', []),
            "query_type": result.get('query_type', 'unknown'),
            "metadata": result.get('metadata', {})
        }
        
        # Add clarification-specific fields if applicable
        if result.get('query_type') == 'clarification':
            history_entry['original_query'] = result.get('metadata', {}).get('original_query', '')
            history_entry['matched_types'] = result.get('metadata', {}).get('matched_types', [])
        
        self.conversation_history[session_id].append(history_entry)
        
        # Keep only last 10 exchanges
        if len(self.conversation_history[session_id]) > 10:
            self.conversation_history[session_id] = self.conversation_history[session_id][-10:]
    
    def _error_response(self, message: str, error_type: str, retry: bool = False) -> Dict:
        """
        STEP 14.5: Error handling - return standardized error response
        """
        return {
            "status": "error",
            "response": message,
            "sources": [],
            "confidence": 0.0,
            "error_type": error_type,
            "retry": retry,
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "model": "error"
            }
        }
    
    def get_health_status(self) -> Dict:
        """Get pipeline health status"""
        if not self.is_ready:
            return {
                "status": "down",
                "message": "Pipeline not initialized",
                "components": {}
            }
        
        try:
            return {
                "status": "healthy",
                "message": "Pipeline operational",
                "components": {
                    "embedding_model": "loaded",
                    "faiss_index": f"{self.rag_chatbot.search_engine.index.ntotal} vectors",
                    "chunks": f"{len(self.rag_chatbot.search_engine.chunks_data)} documents",
                    "llm": self.rag_chatbot.model_name,
                    "ollama": "connected" if self.rag_chatbot._check_ollama_availability() else "disconnected"
                },
                "active_sessions": len(self.conversation_history),
                "metrics": self.rag_chatbot.get_quality_metrics()
            }
        except Exception as e:
            return {
                "status": "degraded",
                "message": str(e),
                "components": {}
            }
    
    def get_session_history(self, session_id: str) -> List[Dict]:
        """Get full conversation history for a session"""
        if session_id not in self.conversation_history:
            return []
        return self.conversation_history[session_id]
    
    def clear_session_history(self, session_id: str) -> bool:
        """Clear conversation history and vector storage for a session"""
        cleared = False
        if session_id in self.conversation_history:
            del self.conversation_history[session_id]
            cleared = True
        if session_id in self.session_indices:
            del self.session_indices[session_id]
            cleared = True
        if session_id in self.session_chunks:
            del self.session_chunks[session_id]
            cleared = True
        return cleared
    
    def export_quality_metrics(self) -> Dict:
        """Export quality metrics from RAG chatbot"""
        if not self.is_ready:
            return {}
        
        try:
            metrics = self.rag_chatbot.get_quality_metrics()
            return metrics
        except Exception as e:
            logger.error(f"Failed to export metrics: {str(e)}")
            return {}


# Global pipeline instance (singleton)
_pipeline_instance: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    """Get or create global pipeline instance"""
    global _pipeline_instance
    
    if _pipeline_instance is None:
        _pipeline_instance = RAGPipeline()
    
    return _pipeline_instance


def initialize_pipeline() -> RAGPipeline:
    """Initialize pipeline at startup"""
    global _pipeline_instance
    
    if _pipeline_instance is None:
        logger.info("Initializing RAG Pipeline...")
        _pipeline_instance = RAGPipeline()
    
    return _pipeline_instance


def shutdown_pipeline():
    """Shutdown pipeline resources"""
    global _pipeline_instance
    
    if _pipeline_instance:
        logger.info("Shutting down RAG Pipeline...")
        # Save metrics before shutdown
        try:
            _pipeline_instance.rag_chatbot.save_quality_metrics()
            logger.info("[OK] Quality metrics saved")
        except Exception as e:
            logger.error(f"Error saving metrics: {str(e)}")
        
        _pipeline_instance = None
