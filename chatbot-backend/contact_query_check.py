#!/usr/bin/env python3
"""Display contact query outputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from production_rag import ProductionRAG

rag = ProductionRAG()

queries = [
    "What is your phone number?",
    "contact information",
    "How can I reach you?",
    "What are CSU's contact details?",
]

for q in queries:
    print(f"\n{'='*70}")
    print(f"QUERY: {q}")
    print(f"{'='*70}")
    result = rag.answer_query(q)
    answer = result['answer']
    print(answer)
    print(f"\n[Chunks used: {len(result.get('chunks', []))}]")
