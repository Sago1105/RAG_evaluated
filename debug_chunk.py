# debug_retrieval.py
from loader import load_documents
from chunker import split_documents
from embedding import Embedder
import numpy as np

documents = load_documents("PDF/Operational-Guidelines-of-PMAY-U.pdf")
chunks = split_documents(documents)

# ---- Check 1: does eligibility content exist, and where ----
print("=== Keyword search ===")
for i, chunk in enumerate(chunks):
    text = chunk.page_content.lower()
    if "eligib" in text or "ews" in text or "lig" in text or "mig" in text or "annual income" in text:
        print(f"--- chunk {i} (page {chunk.metadata.get('page')}) ---")
        print(chunk.page_content[:300])
        print()

# ---- Check 2: how well does the query actually score against known-good chunks ----
print("=== Cosine similarity check ===")
embedder = Embedder()
query_vec = embedder.embed_text("Who is eligible for PMAY?")

target_indices = [53, 54, 55, 56, 57, 67]
for idx in target_indices:
    chunk_vec = embedder.embed_text(chunks[idx].page_content)
    q = query_vec / np.linalg.norm(query_vec)
    c = chunk_vec / np.linalg.norm(chunk_vec)
    score = float(np.dot(q, c))
    print(f"chunk {idx}: {score:.4f}")

    print("=== Specific query test ===")
specific_query = "What is the income limit for EWS and LIG households under PMAY?"
query_vec = embedder.embed_text(specific_query)

for idx in target_indices:
    chunk_vec = embedder.embed_text(chunks[idx].page_content)
    q = query_vec / np.linalg.norm(query_vec)
    c = chunk_vec / np.linalg.norm(chunk_vec)
    score = float(np.dot(q, c))
    print(f"chunk {idx}: {score:.4f}")