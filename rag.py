from indexer import client
from retriever import retrieve

CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You answer questions using ONLY the context provided.
Rules:
- If the answer is not in the context, say exactly: "I couldn't find that in the document."
- Do not use outside knowledge.
- After each fact, cite its source like [1] or [2].
- Keep the answer short and clear."""


def build_context(hits: list[dict]) -> str:
    """Number each chunk so the model can cite it as [1], [2], ..."""
    return "\n\n".join(
        f"[{n}] (page {hit['page']})\n{hit['text']}" for n, hit in enumerate(hits, start=1)
    )


def answer(question: str, top_k: int = 5) -> dict:
    hits = retrieve(question, top_k)                 # step 4: find relevant chunks
    context = build_context(hits)

    response = client.chat.completions.create(       # step 5: generate from those chunks
        model=CHAT_MODEL,
        temperature=0,                               # same question -> same answer
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return {
        "answer": response.choices[0].message.content,
        "sources": [{"ref": n, "page": hit["page"], "score": round(hit["score"], 3)}
                    for n, hit in enumerate(hits, start=1)],
    }


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or 'quit'): ").strip()
        if question.lower() in {"quit", "exit", ""}:
            break
        result = answer(question)
        print("\nANSWER:\n" + result["answer"])
        print("\nSOURCES:")
        for source in result["sources"]:
            print(f"  [{source['ref']}] page {source['page']}  (score {source['score']})")