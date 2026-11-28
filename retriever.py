import json

import faiss

from indexer import CHUNKS_PATH, INDEX_PATH, embed

index = faiss.read_index(INDEX_PATH)
with open(CHUNKS_PATH, encoding="utf-8") as f:
    chunks = json.load(f)


def retrieve(question: str, top_k: int = 5) -> list[dict]:
    """Return the top_k chunks most similar to the question, best first."""
    query_vector = embed([question])                 
    k = min(top_k, index.ntotal)                      
    scores, ids = index.search(query_vector, k)       

    results = []
    for score, chunk_id in zip(scores[0], ids[0]):
        chunk = chunks[chunk_id]
        results.append({"score": float(score), "page": chunk["page"], "text": chunk["text"]})
    return results


if __name__ == "__main__":
    question = "What experience does this person have with Python?"
    for rank, hit in enumerate(retrieve(question), start=1):
        print(f"\n#{rank}  score={hit['score']:.3f}  page={hit['page']}")
        print(hit["text"][:300])