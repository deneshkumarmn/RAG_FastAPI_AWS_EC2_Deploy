import json
import os
import shutil

import faiss
from fastapi import FastAPI, File, UploadFile

import retriever
from indexer import CHUNKS_PATH, INDEX_PATH, build_index
from rag import answer

os.makedirs("uploads", exist_ok=True)
app = FastAPI(title="RAG API")


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    # 1. save the uploaded PDF
    path = f"uploads/{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # 2. extract -> chunk -> embed -> save index (your existing code)
    build_index(path)

    # 3. reload the new index into memory so /ask uses it straight away
    retriever.index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        retriever.chunks = json.load(f)

    return {"message": f"{file.filename} uploaded and indexed"}


@app.get("/ask")
def ask(question: str):
    return answer(question)          # retrieve -> LLM (your existing code)