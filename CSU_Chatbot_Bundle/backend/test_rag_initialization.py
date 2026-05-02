import logging
import sys
import os

# Setup logging to stdout
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def test_init():
    try:
        from production_rag import ProductionRAG
        from dotenv import load_dotenv
        
        load_dotenv()
        
        logger.info("Initializing ProductionRAG...")
        # ProductionRAG reads USE_CHUNKS3/4 from env or args. 
        # Since I set USE_CHUNKS4=false in .env, it should use the new production files.
        rag = ProductionRAG()
        
        logger.info("=" * 50)
        logger.info("INITIALIZATION SUCCESSFUL")
        logger.info(f"  FAISS Index count: {rag.faiss_index.ntotal}")
        logger.info(f"  Chunks loaded: {len(rag.chunks)}")
        logger.info("=" * 50)
        
        # Test a simple retrieval
        query = "What is SOC Central?"
        logger.info(f"Testing retrieval for: '{query}'")
        query_embedding = rag.embed_query(query)
        results = rag.retrieve_chunks(query_embedding, top_k=3, query_text=query)
        
        logger.info(f"Found {len(results)} results:")
        for i, res in enumerate(results, 1):
            logger.info(f"[{i}] Score: {res['similarity_score']:.4f} | Chunk: {res['chunk_id']}")
            logger.info(f"    Text: {res['text'][:100]}...")
            
        if len(results) > 0 and results[0]['similarity_score'] > 0.5:
             logger.info("\nSUCCESS: RAG is working correctly with the new index.")
        else:
             logger.warning("\nWARNING: Retrieval scores are lower than expected. Check if 'SOC Central' is in chunk.json.")

    except Exception as e:
        logger.error(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    test_init()
