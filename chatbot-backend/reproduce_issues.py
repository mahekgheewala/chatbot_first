import sys
import os

# Add the current directory to sys.path to import local modules
sys.path.append(os.getcwd())

from query_preprocessor import QueryPreprocessor
from topic_filter import TopicFilter, QueryTopic
from production_rag import ProductionRAG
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
    
    # 3. Identity Detection (Simulated)
    factual_keywords = ["price", "pricing", "location", "address", "phone", "email", "contact", "services", "products"]
    is_greeting_or_identity = any(k in processed_query.lower() for k in [
        "hello", "hi ", "hey", "who are you", "what is csu",
        "about your company", "tell me about yourself", "your company",
        "tell me about ur", "about urself", "about yourself", "ur self",
        "introduce yourself", "describe yourself", "what do you do",
        "who is csu", "what are you"
    ])
    print(f"Is Identity Detection (Current): {is_greeting_or_identity}")

if __name__ == "__main__":
    queries = [
        "services",
        "about all pricing",
        "heyy, where r u loceted"
    ]
    for q in queries:
        test_query(q)
