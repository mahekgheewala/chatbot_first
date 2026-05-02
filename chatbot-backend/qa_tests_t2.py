import os
import sys
import json

# Add current dir to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from production_rag import ProductionRAG
from retrieval_engine import RetrievalEngine

def run_tests():
    print("="*80)
    print("INITIALIZING RAG (This will load FAISS and Models)")
    print("="*80)
    
    try:
        rag = ProductionRAG()
        print("[SUCCESS] RAG Initialized.")
    except Exception as e:
        print(f"[CRITICAL FAILURE] Could not load RAG: {e}")
        return

    queries = [
        # GROUP 4
        ("4.1", "what are your products"),
        ("4.2", "products"),
        ("4.3", "tell me about CXO MAP"),
        ("4.4", "what tools do you use for automation"),
        ("4.5", "SOC Central features"),
        # GROUP 5
        ("5.1", "contact information"),
        ("5.2", "phone number"),
        ("5.3", "how do I connect with you"),
        ("5.4", "reach out"),
        ("5.5", "talk to someone"),
        ("5.6", "where are your offices"),
        # GROUP 6
        ("6.1", "What is the CSU virtual assistant and what can it help with"),
        ("6.2", "who are you"),
        # GROUP 7
        ("7.1", "what services do you offer"),
        ("7.2", "penetration testing"),
        ("7.3", "cyber SOC"),
        # GROUP 8
        ("8.1", "pricing plans and costs"),
        ("8.2", "training"),
        ("8.3", "what is the weather today"),
    ]

    for test_id, query in queries:
        print("\n" + "="*80)
        print(f"TEST {test_id} - QUERY: '{query}'")
        print("="*80)
        
        try:
            # 1. semantic_search
            raw_chunks = rag.engine.semantic_search(query, top_k=5)
            
            # 8.1 / 8.3 check logic
            max_sim = max([c.get('similarity_score', 0) for c in raw_chunks], default=0)
            if test_id in ["8.1", "8.3"]:
                print(f"[INFO] Max similarity score: {max_sim:.4f}")
                if max_sim < 0.25:
                    print("[INFO] Fallback/Keyword search would trigger here.")
                    keyword_chunks = rag.engine.keyword_search(query, top_k=5)
                    print(f"[INFO] Keyword search returned {len(keyword_chunks)} chunks.")
                    if keyword_chunks:
                        raw_chunks.extend(keyword_chunks)
            
            # 2. rerank
            is_followup = False
            working_chunks = rag.engine.rerank(query, raw_chunks, top_n=5, is_followup=is_followup)
            
            # 3. Report
            print("RANK | CHUNK_ID | CHUNK_TIER | SECTION | SIM_SCORE | RERANK | TEXT")
            print("-" * 80)
            
            for i, chunk in enumerate(working_chunks):
                chunk_id = chunk.get('chunk_id', 'UNKNOWN')
                tier = chunk.get('chunk_tier', 'UNKNOWN')
                section = str(chunk.get('section', 'UNKNOWN'))[:15]
                sim = chunk.get('similarity_score', 0.0)
                rerank = chunk.get('rerank_score', 0.0)
                text = chunk.get('text', '').replace('\n', ' ')[:50]
                
                print(f"{i+1:4} | {chunk_id:8} | {tier:10} | {section:15} | {sim:.4f} | {rerank:.4f} | {text}")
                
        except Exception as e:
            print(f"[ERROR] Failed to run test {test_id}: {e}")

if __name__ == "__main__":
    run_tests()
