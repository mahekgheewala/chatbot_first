
import sys
from pathlib import Path
import logging

# Add current dir to path
sys.path.insert(0, str(Path(__file__).parent))

from production_rag import ProductionRAG
from response_router import ResponseRouter, initialize_response_router

# Setup logging to see what's happening
logging.basicConfig(level=logging.INFO)

from static_responses import initialize_static_handler
from intent_classifier import initialize_intent_classifier

def test_queries():
    rag = ProductionRAG(use_chunks3=True)
    initialize_intent_classifier(rag.embedding_model)
    initialize_static_handler()
    router = initialize_response_router(rag)
    
    queries = [
        "industries u serve?",
        "who can be your customer",
        "industries you serve"
    ]
    
    for q in queries:
        print(f"\n{'='*70}")
        print(f"USER QUERY: {q}")
        print(f"{'='*70}")
        response, handler = router.execute(q)
        print(f"HANDLER: {handler}")
        print(f"RESPONSE:\n{response}")

if __name__ == "__main__":
    test_queries()
