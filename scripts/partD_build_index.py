"""Rebuild the persisted ChromaDB collection (cosine distance) from data/help_center.json.

One command, from the repository root:   python scripts/partD_build_index.py
The chroma_store/ folder is in .gitignore, so this script is how anyone recreates it.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app.backends import backend_summary
from app.retrieval import build_index, filtered_query

info = build_index()
print(f"Backend: {backend_summary()}")
print(f"Collection 'help_center' rebuilt: count = {info['count']}, vector dimension = {info['dim']}, "
      f"max |norm - 1| = {info['max_norm_dev']:.2e}")
print("Metadata-filtered query (category = RF, 'How do I get my money back?'):")
for doc_id, sim, doc in filtered_query("How do I get my money back?", "RF"):
    print(f"  {doc_id}  similarity {sim:.4f}  {doc}")
