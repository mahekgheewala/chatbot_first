import json
d=json.load(open('data/chunks/chunks.json'))
chunks=d['chunks']
print('Sample of first 5 chunk IDs and their page_urls:')
for c in chunks[:5]:
    print(f"  {c['chunk_id']} | {c['page_url']} | {c['section_heading']}")
print()
print('Sample of last 5 chunk IDs and their page_urls:')
for c in chunks[-5:]:
    print(f"  {c['chunk_id']} | {c['page_url']} | {c['section_heading']}")
