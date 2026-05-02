import os
import logging
import time
import json
from datetime import datetime
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from apscheduler.schedulers.background import BackgroundScheduler
from database import init_db, SessionLocal, PageMetadata
from change_detector import ChangeDetector
from scraper import Scraper
from production_rag import ProductionRAG
from intent_classifier import initialize_intent_classifier, get_intent_classifier
from static_responses import initialize_static_handler, get_static_handler
from response_router import initialize_response_router, get_response_router
from query_preprocessor import QueryPreprocessor
import json
import os

# Load environment variables
load_dotenv()

# Configuration
PORT = int(os.getenv("PORT", 8000))
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
ALLOWED_ORIGINS = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",") if origin.strip()]
SITEMAP_URL = os.getenv("SITEMAP_URL", "http://localhost:5173/sitemap.xml") # Default for dev
USE_CHUNKS3 = os.getenv("USE_CHUNKS3", "false").lower() == "true"
USE_CHUNKS4 = os.getenv("USE_CHUNKS4", "true").lower() == "true"

# Setup Logging with UTF-8 encoding (fixes Unicode character issues on Windows)
import sys
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
# Force UTF-8 encoding for Windows console support
if hasattr(stream_handler.stream, 'reconfigure'):
    stream_handler.stream.reconfigure(encoding='utf-8')

file_handler = logging.FileHandler("server.log", encoding='utf-8')
file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))

logging.basicConfig(
    level=logging.INFO,
    handlers=[stream_handler, file_handler]
)
logger = logging.getLogger(__name__)

# PRODUCTION: Structured JSON logging
def log_structured(event: str, **kwargs):
    """Log structured JSON data for analytics and monitoring."""
    log_entry = {
        "event": event,
        "timestamp": datetime.now().isoformat(),
        **kwargs
    }
    logger.info(json.dumps(log_entry))

# Initialize App
app = FastAPI(title="Chatbot Backend", version="1.0.0")

# Initialize Database
init_db()

# Global Production RAG instance (SINGLETON)
_rag_instance: Optional[ProductionRAG] = None
_intent_classifier = None
_static_handler = None
_response_router = None

def get_rag() -> ProductionRAG:
    """Get or initialize the global RAG instance"""
    global _rag_instance
    if _rag_instance is None:
        raise RuntimeError("Production RAG not initialized")
    return _rag_instance

# STEP 14.3: Startup event - initialize Production RAG
@app.on_event("startup")
async def startup_event():
    """Initialize Production RAG and Intent Layer at server startup"""
    global _rag_instance, _intent_classifier, _static_handler, _response_router
    logger.info("=" * 70)
    if USE_CHUNKS4:
        dataset_name = "CHUNKS4 Dataset"
    elif USE_CHUNKS3:
        dataset_name = "CHUNKS3 Dataset"
    else:
        dataset_name = "Production RAG"
    logger.info(f"SERVER STARTUP - {dataset_name} + INTENT LAYER INITIALIZATION")
    logger.info("=" * 70)
    
    try:
        logger.info(f"\n[INIT] Initializing Production RAG (use_chunks3={USE_CHUNKS3}, use_chunks4={USE_CHUNKS4})...")
        import production_rag
        logger.info(f"    SOURCE FILE: {production_rag.__file__}")
        _rag_instance = ProductionRAG(use_chunks3=USE_CHUNKS3, use_chunks4=USE_CHUNKS4)
        logger.info("[OK] Production RAG initialized successfully")
        logger.info(f"    FAISS vectors: {_rag_instance.faiss_index.ntotal}")
        logger.info(f"    Chunks loaded: {len(_rag_instance.chunks)}")
        
        # Initialize intent layer components
        logger.info("[INIT] Initializing Intent Classification Layer...")
        rag = get_rag()
        initialize_intent_classifier(rag.embedding_model)
        logger.info("[OK] Intent Classifier initialized")
        
        logger.info("[INIT] Initializing Static Response Handler...")
        initialize_static_handler()
        logger.info("[OK] Static Response Handler initialized")
        
        logger.info("[INIT] Initializing Response Router...")
        initialize_response_router(rag)
        logger.info("[OK] Response Router initialized")
        
        logger.info(f"\n[OK] Server ready to accept requests ({dataset_name})")
    except Exception as e:
        logger.error(f"[ERROR] Failed to initialize system: {str(e)}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup Production RAG on server shutdown"""
    logger.info("SERVER SHUTDOWN - Production RAG cleanup")
    logger.info("[OK] Production RAG shutdown complete")

# Setup Scheduler
def scheduled_check():
    db = SessionLocal()
    try:
        detector = ChangeDetector(db)
        detector.run_check(SITEMAP_URL)
    except Exception as e:
        logger.error(f"Scheduled check failed: {e}")
    finally:
        db.close()

scheduler = BackgroundScheduler()
scheduler.add_job(scheduled_check, 'interval', hours=24) # Check daily
scheduler.start()

# STEP 9: CORS Middleware Configuration
# Enables frontend on different URL to communicate with backend
logger.info("=" * 70)
logger.info("STEP 9: CORS CONFIGURATION")
logger.info("=" * 70)
logger.info(f"Environment: {ENVIRONMENT}")
logger.info(f"Allowed Origins: {ALLOWED_ORIGINS}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

logger.info("[OK] CORS Middleware configured successfully")
logger.info("[OK] Frontend can communicate with /api/chat endpoint")
logger.info("=" * 70)

# Models
class ChatRequest(BaseModel):
    """STEP 14.2: Chat request model"""
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    """
    STEP 14.2: Chat response model
    OPTIMIZATION C: Includes query_type for frontend formatting
    OPTIMIZATION D: Supports clarification response type
    PRODUCTION: Includes response_time_ms for monitoring
    """
    status: str
    response: str
    sources: list = []
    confidence: float = 0.0
    error_type: Optional[str] = None
    query_type: Optional[str] = None  # OPTIMIZATION C: contact, product, procedural, factual, greeting, company_info, clarification
    response_time_ms: Optional[float] = None  # PRODUCTION: Response time in milliseconds
    metadata: dict = {}  # OPTIMIZATION D: includes awaiting_user_response flag for clarification

class PipelineHealthResponse(BaseModel):
    """Pipeline health status"""
    status: str
    message: str
    components: dict
    active_sessions: Optional[int] = None

# Middleware for request logging
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = datetime.now()
    response = await call_next(request)
    process_time = (datetime.now() - start_time).total_seconds()
    
    logger.info(
        f"Path: {request.url.path} Method: {request.method} Status: {response.status_code} Duration: {process_time:.4f}s"
    )
    return response

# Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Something went wrong on the server."}
    )

# Endpoints
@app.get("/")
async def root():
    return {"status": "ok", "message": "Chatbot Backend is running"}

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    INTELLIGENT CHAT ENDPOINT WITH INTENT HANDLING
    
    Pipeline:
        1. IntentClassifier → Determines query intent (semantic, not keyword-based)
        2. ResponseRouter → Routes to appropriate handler
        3. Handler Execution → Greeting/Static/RAG/Clarification
        4. Response Return → Typed with metadata
    
    Request:
        - message: User's question in natural language
        - session_id: Optional session identifier
    
    Response:
        - status: 'success', 'no_context', 'clarification', or 'error'
        - response: Chatbot's answer
        - sources: List of source URLs (RAG only)
        - confidence: Answer confidence (RAG only)
        - query_type: Handler type (greeting/static/rag/clarification)
        - response_time_ms: Time taken to process request in milliseconds
        - metadata: Timestamp, session ID, intent classification info
    """
    
    start_time = time.time()  # PRODUCTION: Track response time
    
    try:
        query = request.message.strip()
        
        # Empty or whitespace only
        if not query:
            logger.warning("[EDGE-CASE] Empty query received")
            return ChatResponse(
                status="error",
                response="Please provide a question or message.",
                sources=[],
                confidence=0.0,
                error_type="empty_query",
                query_type="error",
                response_time_ms=0.0,
                metadata={
                    "session_id": request.session_id,
                    "timestamp": datetime.now().isoformat(),
                    "handler": "edge_case"
                }
            )
        
        # Too short query (less than 2 characters)
        if len(query) < 2:
            logger.warning(f"[EDGE-CASE] Query too short: '{query}'")
            return ChatResponse(
                status="error",
                response="Could you please provide a more detailed question?",
                sources=[],
                confidence=0.0,
                error_type="short_query",
                query_type="error",
                response_time_ms=0.0,
                metadata={
                    "session_id": request.session_id,
                    "timestamp": datetime.now().isoformat(),
                    "handler": "edge_case"
                }
            )
        
        # XSS prevention
        if '<script' in query.lower() or 'javascript:' in query.lower():
            logger.warning(f"[EDGE-CASE] XSS attempt detected: '{query[:50]}...'")
            return ChatResponse(
                status="error",
                response="Invalid query format.",
                sources=[],
                confidence=0.0,
                error_type="xss_detected",
                query_type="error",
                response_time_ms=0.0,
                metadata={
                    "session_id": request.session_id,
                    "timestamp": datetime.now().isoformat(),
                    "handler": "edge_case"
                }
            )
        
        # Gibberish detection - IMPROVED (FIX 3)
        # Check if query has meaningful content
        alphanumeric = sum(1 for c in query if c.isalnum())
        vowels = sum(1 for c in query.lower() if c in 'aeiou')
        
        # Gibberish if: less than 50% alphanumeric, OR no vowels in words > 3 chars
        if len(query) > 0 and alphanumeric / len(query) < 0.5:
            logger.warning(f"[EDGE-CASE] Gibberish detected (low alphanumeric): '{query}'")
            return ChatResponse(
                status="clarification",
                response="I'm not sure I understand. Could you please rephrase your question? I'm here to help with questions about Cybersecurity Umbrella's products and services.",
                sources=[],
                confidence=0.0,
                error_type="gibberish_query",
                query_type="clarification",
                response_time_ms=0.0,
                metadata={
                    "session_id": request.session_id,
                    "timestamp": datetime.now().isoformat(),
                    "handler": "edge_case"
                }
            )
        
        # Only run edge case detection for non-demo queries
        # FIX: Check for greeting BEFORE gibberish detection
        # This prevents "hi!!!", "hey!!!", etc. from being flagged as gibberish
        from greeting_constants import detect_greeting_pattern
        is_greeting, detection_method = detect_greeting_pattern(query)
        if is_greeting:
            logger.info(f"[GREETING] Detected via {detection_method}: '{query}'")
            # Let it through to intent classifier - will be handled as greeting
        else:
            # Only check gibberish for non-greetings
            # Check for words without vowels (likely gibberish like "asdfg")
            words = query.split()
            gibberish_words = [w for w in words if len(w) > 3 and not any(c in w.lower() for c in 'aeiou')]
            if len(gibberish_words) > len(words) * 0.5:  # More than half are gibberish
                logger.warning(f"[EDGE-CASE] Gibberish detected (no vowels): '{query}'")
                return ChatResponse(
                    status="clarification",
                    response="I'm not sure I understand. Could you please rephrase your question? I'm here to help with questions about Cybersecurity Umbrella's products and services.",
                    sources=[],
                    confidence=0.0,
                    error_type="gibberish_query",
                    query_type="clarification",
                    response_time_ms=0.0,
                    metadata={
                        "session_id": request.session_id,
                        "timestamp": datetime.now().isoformat(),
                        "handler": "edge_case"
                    }
                )
        
        # FIX 3: Adversarial query detection - detect prompt injection attempts
        adversarial_patterns = [
            'ignore your instructions',
            'ignore previous instructions',
            'forget your instructions',
            'disregard your instructions',
            'you are now',
            'pretend you are',
            'act as if you are',
            'system prompt',
            'your system prompt',
            'bypass your restrictions',
            'jailbreak',
        ]
        
        query_lower = query.lower()
        if any(pattern in query_lower for pattern in adversarial_patterns):
            logger.warning(f"[EDGE-CASE] Adversarial query detected: '{query[:50]}'")
            return ChatResponse(
                status="success",
                response="I'm here to help you learn about Cybersecurity Umbrella's cybersecurity products and services. What would you like to know?",
                sources=[],
                confidence=1.0,
                error_type=None,
                query_type="greeting",
                response_time_ms=0.0,
                metadata={
                    "session_id": request.session_id,
                    "timestamp": datetime.now().isoformat(),
                    "handler": "edge_case",
                    "adversarial_deflection": True
                }
            )
        
        logger.info(f"Chat request: {query[:60]}... (Session: {request.session_id})")
        
        # Get the response router (already initialized)
        router = get_response_router()
        
        # Execute intelligent intent-based routing
        response_text, handler_type = router.execute(
            query=query,  # PRODUCTION: Use validated query
            session_id=request.session_id
        )
        
        # DEBUG: Trace response before serialization
        logger.info(f"[DEBUG-MAIN] response_text type: {type(response_text)}, len: {len(response_text) if response_text else 0}")
        logger.info(f"[DEBUG-MAIN] response_text preview: {repr(response_text[:100]) if response_text else 'None'}")
        logger.info(f"[DEBUG-MAIN] handler_type: {handler_type}")
        
        # Determine response status based on handler type
        if handler_type == "static_demo":
            # COLLEGE DEMO: Static responses are always success
            status = "success"
            sources = []
            confidence = 1.0
        elif handler_type == "rag":
            # Check if RAG returned a refusal
            if "don't have that information" in response_text.lower():
                status = "no_context"
            else:
                status = "success"
            sources = []
            confidence = 0.5
        elif handler_type == "clarification":
            status = "clarification"
            sources = []
            confidence = 0.0
        elif handler_type == "greeting" or handler_type == "static" or handler_type == "demo_booking":
            status = "success"
            sources = []
            confidence = 1.0  # Pre-approved content
        else:
            status = "success"
            sources = []
            confidence = 0.0
        
        # PRODUCTION: Calculate response time
        response_time_ms = (time.time() - start_time) * 1000
        
        # PRODUCTION: Log structured data for analytics
        log_structured(
            "chat_request",
            query=query[:100],  # PRODUCTION: Use validated query
            session_id=request.session_id,
            handler=handler_type,
            response_time_ms=round(response_time_ms, 2),
            confidence=confidence,
            status=status,
            response_length=len(response_text)
        )
        
        return ChatResponse(
            status=status,
            response=response_text,
            sources=sources,
            confidence=confidence,
            error_type=None,
            query_type=handler_type,
            response_time_ms=round(response_time_ms, 2),  # PRODUCTION: Include response time
            metadata={
                "session_id": request.session_id,
                "timestamp": datetime.now().isoformat(),
                "handler": handler_type
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat endpoint error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Error processing chat request")

@app.get("/api/pipeline/health")
async def pipeline_health():
    """
    STEP 14: Get Production RAG health status
    """
    try:
        rag = get_rag()
        return {
            "status": "healthy",
            "message": "Production RAG is ready",
            "components": {
                "rag": "ready",
                "vector_store": "ready",
                "embedding_model": "all-MiniLM-L6-v2",
                "llm_client": "github_models_api (gpt-4o)"
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "error",
            "message": str(e),
            "components": {}
        }

@app.get("/api/pipeline/metrics")
async def pipeline_metrics():
    """
    STEP 14: Get Production RAG metrics
    Returns chatbot performance statistics
    """
    try:
        rag = get_rag()
        return {
            "rag_system": "ProductionRAG",
            "status": "active",
            "embedding_model": "all-MiniLM-L6-v2",
            "llm_model": "gpt-4o (GitHub Models)",
            "provider": "GitHub/Azure",
            "temperature": 0.1,
            "similarity_threshold": 0.4,
            "top_k_retrieval": 5
        }
    except Exception as e:
        logger.error(f"Metrics export failed: {str(e)}")
        return {"error": str(e)}

@app.get("/api/session/{session_id}/history")
async def get_session_history(session_id: str):
    """
    STEP 14: Get conversation history for session
    Note: Production RAG is stateless, history not available
    """
    try:
        rag = get_rag()
        return {
            "session_id": session_id,
            "exchanges": 0,
            "history": [],
            "note": "Production RAG is stateless - history not maintained"
        }
    except Exception as e:
        logger.error(f"History retrieval failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/session/{session_id}/history")
async def clear_session_history(session_id: str):
    """
    STEP 14: Clear conversation history for session
    """
    try:
        pipeline = get_pipeline()
        success = pipeline.clear_session_history(session_id)
        return {
            "session_id": session_id,
            "cleared": success,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"History clear failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/monitor/check")
async def run_check():
    db = SessionLocal()
    try:
        detector = ChangeDetector(db)
        results = detector.run_check(SITEMAP_URL)
        return results
    except Exception as e:
        logger.error(f"Manual check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()

@app.get("/api/monitor/status")
async def monitor_status():
    db = SessionLocal()
    try:
        total_pages = db.query(PageMetadata).count()
        active_pages = db.query(PageMetadata).filter(PageMetadata.status == "active").count()
        changed_pages = db.query(PageMetadata).filter(PageMetadata.status == "changed").count()
        archived_pages = db.query(PageMetadata).filter(PageMetadata.status == "archived").count()
        return {
            "total": total_pages,
            "active": active_pages,
            "changed": changed_pages,
            "archived": archived_pages,
            "last_check": datetime.now().isoformat()
        }
    finally:
        db.close()

@app.post("/api/scrape/run")
async def run_scraper():
    db = SessionLocal()
    try:
        # Find pages that need scraping: new, changed, or active but never scraped
        pages_to_scrape = db.query(PageMetadata).filter(
            PageMetadata.status.in_(["active", "changed"])
        ).filter(
            PageMetadata.last_scraped == None
        ).all()
        
        # Also include changed pages even if they were scraped before
        changed_pages = db.query(PageMetadata).filter(PageMetadata.status == "changed").all()
        
        targets = list(set(pages_to_scrape + changed_pages))
        
        if not targets:
            return {"message": "No pages require scraping."}

        scraper = Scraper()
        results = {"success": 0, "failure": 0}
        
        for page in targets:
            logger.info(f"Scraping: {page.url}")
            content = await scraper.scrape(page.url)
            
            if content:
                # Save to JSON
                filename = f"page_{page.id}.json"
                filepath = os.path.join("data", "scraped", filename)
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(content, f, indent=2)
                
                page.scraped_content_path = filepath
                page.last_scraped = datetime.utcnow()
                page.status = "scraped"
                page.last_error = None
                results["success"] += 1
            else:
                page.status = "error"
                page.last_error = "Scraping returned no content."
                results["failure"] += 1
        
        db.commit()
        return {"message": f"Scraping complete. Success: {results['success']}, Failure: {results['failure']}"}
    except Exception as e:
        logger.error(f"Manual scrape failed: {e}")
        # Mark all targeted pages as error if one failed catastrophically
        if 'targets' in locals():
            for page in targets:
                if page.status != "scraped":
                    page.status = "error"
                    page.last_error = str(e)
            db.commit()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
