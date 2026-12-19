from pathlib import Path
import json

from src.ingestion import extract_pdf_text
from src.security import prepare_for_llm

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
CHUNK_OUTPUT = BASE_DIR / "output" / "chunks.json"

CHUNK_SIZE = 50
CHUNK_OVERLAP = 10


def split_text(
    text: str,
    chunk_size: int,
    overlap: int
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and < chunk_size"
        )

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk:
            chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks


def main():

    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    all_chunks = []

    for pdf_path in pdf_files:

        pages = extract_pdf_text(pdf_path)
        document_chunk_count = 0

        for page in pages:

            if not page["text"].strip():
                continue

            # Mask PII before chunking
            safe_text = prepare_for_llm(page["text"])

            chunks = split_text(
                safe_text,
                CHUNK_SIZE,
                CHUNK_OVERLAP
            )

            for index, chunk in enumerate(chunks, start=1):

                document_chunk_count += 1

                all_chunks.append({
                    "chunk_id": (
                        f"{pdf_path.stem}"
                        f"_p{page['page']}_c{index}"
                    ),
                    "source": pdf_path.name,
                    "page": page["page"],
                    "chunk_index": document_chunk_count,
                    "word_count": len(chunk.split()),
                    "text": chunk,
                })

        print(f"\nDocument: {pdf_path.name}")
        print(f"Pages: {len(pages)}")
        print(f"Chunks: {document_chunk_count}")

    if not all_chunks:
        raise ValueError("No chunks generated.")

    CHUNK_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    CHUNK_OUTPUT.write_text(
        json.dumps(
            all_chunks,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8",
    )

    print("\n========== CHUNKING SUMMARY ==========")
    print(f"Total documents: {len(pdf_files)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")
    print(f"Saved to: {CHUNK_OUTPUT}")

    print("\n========== SAMPLE CHUNKS ==========")

    for chunk in all_chunks[:3]:
        print(json.dumps(chunk, indent=2))


if __name__ == "__main__":
    main()