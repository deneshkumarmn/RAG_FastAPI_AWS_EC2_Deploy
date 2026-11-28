
from typing import List 
from pypdf import PdfReader


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or "" 
        pages.append({"page": page_number, "text": text})
    return pages


if __name__ == "__main__":
    pages = extract_text("/home/denesh01/projects/rag/Resume.pdf")       
    print(f"Extracted {len(pages)} pages")
    print(pages)      