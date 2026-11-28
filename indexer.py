import json

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from chunker import chunk_pages
from extracttext import extract_text

load_dotenv()                        # reads OPENAI_API_KEY from the .env file
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"
INDEX_PATH = "index.faiss"           # the vectors
CHUNKS_PATH = "chunks.json"          # the text + page number for each vector


def embed(texts: list[str]) -> np.ndarray:
    """Turn a list of texts into a matrix of vectors (one row per text)."""
    vectors = []
    for start in range(0, len(texts), 100):              # send 100 texts per API call
        batch = texts[start:start + 100]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    vectors = np.array(vectors, dtype="float32")         # FAISS needs float32
    faiss.normalize_L2(vectors)                          # length 1, so dot product = cosine similarity
    return vectors


def build_index(pdf_path: str):
    pages = extract_text(pdf_path)
    chunks = chunk_pages(pages)
    vectors = embed([chunk["text"] for chunk in chunks])

    index = faiss.IndexFlatIP(vectors.shape[1])          # IP = inner (dot) product
    index.add(vectors)                                   # row i in the index = chunks[i]

    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"Indexed {index.ntotal} chunks, {vectors.shape[1]} dimensions each")
    print(f"Saved {INDEX_PATH} and {CHUNKS_PATH}")


if __name__ == "__main__":
    build_index("Resume.pdf")