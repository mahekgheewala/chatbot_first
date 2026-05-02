import sys
import os
import re

# Add the current directory to sys.path to import local modules
sys.path.append(os.getcwd())

from query_preprocessor import QueryPreprocessor
from topic_filter import TopicFilter, QueryTopic
import logging

# Setup minimal logging
logging.basicConfig(level=logging.INFO)

def test_query(query):
    print(f"\n{'='*50}")
    print(f"TESTING QUERY: {query}")
    print(f"{'='*50}")
    
    # 1. Preprocessing
    processed_query, metadata = QueryPreprocessor.preprocess(query)
    print(f"Processed Query: {processed_query}")
    print(f"Metadata: {metadata}")
    
    # 2. Topic Detection
    topic = TopicFilter.detect_topic(processed_query)
    print(f"Detected Topic: {topic}")
    
    # 3. Identity Detection (Simulated from updated production_rag.py)
    factual_keywords = [
        "price", "pricing", "cost", "plan", "how much",
        "location", "address", "office", "where is", "where are",
        "phone", "email", "contact", "reach",
        "service", "product", "platform", "tool",
        "soc", "cxo", "risk", "training", "compliance"
    ]
    
    # Match logic from production_rag.py
    query_for_identity = query # Simplified for light test
    has_factual_keyword = any(k in processed_query.lower() for k in factual_keywords)
    
    is_greeting_or_identity = any(k in processed_query.lower() for k in [
        "hello", "hi ", "hey", "who are you", "what is csu",
        "about your company", "tell me about yourself", "your company",
        "tell me about ur", "about urself", "about yourself", "ur self",
        "introduce yourself", "describe yourself", "what do you do",
        "who is csu", "what are you"
    ])
    
    if has_factual_keyword:
        is_greeting_or_identity = False
        print(f"[TEST] Factual keyword detected, bypassing identity persona.")
    
    print(f"Is Identity Detection (New Logic): {is_greeting_or_identity}")

if __name__ == "__main__":
    queries = [
        "services",
        "about all pricing",
        "heyy, where r u loceted"
    ]
    for q in queries:
        test_query(q)
