import os
import sys
import time
import requests
import json
from dotenv import load_dotenv

load_dotenv()

# T1.1
print("=== TEST 1.1 ===")
print("GROQ_API_KEY:", "EXISTS" if os.getenv("GROQ_API_KEY") else "MISSING")
print("GROQ_API_KEY_FALLBACK:", "EXISTS" if os.getenv("GROQ_API_KEY_FALLBACK") else "MISSING")
print("GROQ_API_KEY_LEGACY:", "EXISTS" if os.getenv("GROQ_API_KEY_LEGACY") else "MISSING")
print("GITHUB_TOKEN:", "EXISTS" if os.getenv("GITHUB_TOKEN") else "MISSING")

# T1.2
print("\n=== TEST 1.2 ===")
start = time.time()
resp = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
    json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": "Say the word CONNECTED and nothing else."}], "max_tokens": 10, "temperature": 0.0}
)
elapsed = int((time.time() - start) * 1000)
print(f"Status: {resp.status_code}")
print(f"Time: {elapsed}ms")
if resp.status_code == 200:
    print(f"Response: {resp.json()['choices'][0]['message']['content']}")
else:
    print(f"Error: {resp.text}")

# T1.3
print("\n=== TEST 1.3 ===")
for i in range(3):
    start = time.time()
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
        json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": "Say the word CONNECTED and nothing else."}], "max_tokens": 10, "temperature": 0.0}
    )
    elapsed = int((time.time() - start) * 1000)
    print(f"Request {i+1}: Status {resp.status_code}, Time {elapsed}ms")

# T1.4
print("\n=== TEST 1.4 ===")
start = time.time()
resp = requests.post(
    "https://models.inference.ai.azure.com/chat/completions",
    headers={"Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}"},
    json={"model": "Llama-3.3-70B-Instruct", "messages": [{"role": "user", "content": "Say the word FALLBACK and nothing else."}], "max_tokens": 10, "temperature": 0.0}
)
elapsed = int((time.time() - start) * 1000)
print(f"Status: {resp.status_code}")
print(f"Time: {elapsed}ms")
if resp.status_code == 200:
    print(f"Response: {resp.json()['choices'][0]['message']['content']}")
else:
    print(f"Error: {resp.text}")

# T2.1
print("\n=== TEST 2.1 ===")
with open("data/chunks/chunk.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
print(f"Total chunks: {len(chunks)}")
with_tier = sum(1 for c in chunks if "chunk_tier" in c)
print(f"With chunk_tier: {with_tier}")
print(f"Without chunk_tier: {len(chunks) - with_tier}")
print("Last 5 IDs:", [c.get("chunk_id") for c in chunks[-5:]])
ids = {c.get("chunk_id") for c in chunks}
print("chunk_259 exists:", "chunk_259" in ids)
print("chunk_260 exists:", "chunk_260" in ids)
print("chunk_261 exists:", "chunk_261" in ids)
print("chunk_262 exists:", "chunk_262" in ids)
chunk_053 = next((c for c in chunks if c.get("chunk_id") == "chunk_053"), None)
print("chunk_053 exists:", chunk_053 is not None)
if chunk_053:
    print("chunk_053 contains phone:", any(p in chunk_053.get("text", "") for p in ["1800", "-", "04", "phone", "1300"]))

# T2.2
print("\n=== TEST 2.2 ===")
try:
    import faiss
    index = faiss.read_index("data/vector_store/faiss_index.bin")
    print(f"FAISS vectors: {index.ntotal}")
except Exception as e:
    print(f"FAISS error: {e}")

# T2.3
print("\n=== TEST 2.3 ===")
start = time.time()
try:
    import warnings
    warnings.filterwarnings("ignore")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    elapsed = int((time.time() - start) * 1000)
    print("Model loaded successfully")
    print(f"Load time: {elapsed}ms")
    vec = model.encode("test sentence for dimension check")
    print(f"Dimension: {len(vec)}")
except Exception as e:
    print(f"Error: {e}")

# T2.4
print("\n=== TEST 2.4 ===")
start = time.time()
try:
    from sentence_transformers.cross_encoder import CrossEncoder
    model2 = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    elapsed = int((time.time() - start) * 1000)
    print("CrossEncoder loaded successfully")
    print(f"Load time: {elapsed}ms")
except Exception as e:
    print(f"Error: {e}")

# T3.1
print("\n=== TEST 3.1 ===")
try:
    resp = requests.get("http://localhost:8000/api/pipeline/health", timeout=2)
    print(f"Status: {resp.status_code}")
    print(f"Response: {resp.text}")
except Exception as e:
    print(f"Error: {e}")

# T3.2
print("\n=== TEST 3.2 ===")
try:
    resp = requests.get("http://localhost:8000/api/pipeline/metrics", timeout=2)
    print(f"Status: {resp.status_code}")
    print(f"Response: {resp.text[:200]}")
except Exception as e:
    print(f"Error: {e}")
