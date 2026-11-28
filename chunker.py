from extracttext import extract_text


def chunk_pages(pages: list[dict], chunk_size: int = 300, overlap: int = 150) -> list[dict]:
    chunks = []         
    for page in pages:
        text = page["text"]
        for start in range(0, len(text), chunk_size):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "chunk_id": len(chunks),   
                    "page": page["page"],
                    "text": piece,
                })
    return chunks


if __name__ == "__main__":
    pages = extract_text("Resume.pdf")
    chunks = chunk_pages(pages)
    print(f"{len(pages)} pages -> {len(chunks)} chunks")
    for chunk in chunks[:24]:
        print(f"\n--- chunk {chunk['chunk_id']} (page {chunk['page']}) ---")
        print(chunk["text"])