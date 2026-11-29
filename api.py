import json
import os
import shutil
import socket
import time

import boto3
import faiss
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile

import retriever
from indexer import CHUNKS_PATH, INDEX_PATH, build_index
from rag import answer

load_dotenv()
BUCKET = os.environ["S3_BUCKET"]          # shared storage that every server can see
S3_INDEX_KEY = "index/index.faiss"
S3_CHUNKS_KEY = "index/chunks.json"
CHECK_EVERY_SECONDS = 10                  # how often a server checks S3 for a newer index

s3 = boto3.client("s3")                   # uses the EC2 instance's IAM role, no keys in code
os.makedirs("uploads", exist_ok=True)
app = FastAPI(title="RAG API")

state = {"version": None, "last_check": 0.0}


def reload_index_into_memory():
    retriever.index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        retriever.chunks = json.load(f)


def sync_from_s3(force: bool = False):
    """If another server uploaded a newer index to S3, download it and reload."""
    if not force and time.time() - state["last_check"] < CHECK_EVERY_SECONDS:
        return
    state["last_check"] = time.time()
    try:
        version = s3.head_object(Bucket=BUCKET, Key=S3_INDEX_KEY)["ETag"]
    except s3.exceptions.ClientError:
        return                            # nothing in S3 yet: keep the local index
    if version != state["version"]:
        s3.download_file(BUCKET, S3_INDEX_KEY, INDEX_PATH)
        s3.download_file(BUCKET, S3_CHUNKS_KEY, CHUNKS_PATH)
        reload_index_into_memory()
        state["version"] = version


sync_from_s3(force=True)                  # on startup, get the latest shared index


@app.get("/health")
def health():
    # The load balancer calls this. "server" shows WHICH instance answered.
    return {"status": "ok", "server": socket.gethostname()}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    path = f"uploads/{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    build_index(path)                                         # extract -> chunk -> embed -> save
    reload_index_into_memory()

    s3.upload_file(path, BUCKET, f"uploads/{file.filename}")  # keep the PDF in shared storage
    s3.upload_file(INDEX_PATH, BUCKET, S3_INDEX_KEY)          # share the new index with all servers
    s3.upload_file(CHUNKS_PATH, BUCKET, S3_CHUNKS_KEY)
    state["version"] = s3.head_object(Bucket=BUCKET, Key=S3_INDEX_KEY)["ETag"]

    return {"message": f"{file.filename} uploaded and indexed", "server": socket.gethostname()}


@app.get("/ask")
def ask(question: str):
    sync_from_s3()                                            # pick up uploads made on other servers
    result = answer(question)
    result["server"] = socket.gethostname()
    return result