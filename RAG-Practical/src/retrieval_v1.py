from pathlib import Path
import json
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from src.security import prepare_for_llm

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = BASE_DIR / "output" / "chunks.json"
INDEX_PATH = BASE_DIR / "output" / "faiss.index"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 2
MIN_SIMILARITY_SCORE = 0.20


def retrieve(
    query: str,
    model,
    index,
    chunks: list[dict],
    top_k: int = TOP_K,
):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if not chunks or index.ntotal != len(chunks):
        raise ValueError(
            "Chunk count and FAISS index size do not match."
        )

    # Sanitize query before embedding
    safe_query = prepare_for_llm(query)

    query_vector = model.encode(
        [safe_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_vector = np.ascontiguousarray(
        query_vector,
        dtype=np.float32
    )

    # Validate embedding dimensions
    if query_vector.shape != (1, index.d):
        raise ValueError(
            "Query and index dimensions do not match."
        )

    scores, indices = index.search(
        query_vector,
        min(top_k, len(chunks)),
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0 or idx >= len(chunks):
            continue

        chunk = chunks[idx]

        results.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page": chunk.get("page"),
            "text": prepare_for_llm(chunk["text"]),
        })

    return results


def main():

    if not CHUNKS_PATH.exists() or not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Missing chunks or FAISS index. "
            "Run chunking, embeddings, and vector_store first."
        )

    chunks = json.loads(
        CHUNKS_PATH.read_text(encoding="utf-8")
    )

    index = faiss.read_index(str(INDEX_PATH))

    if not chunks or index.ntotal != len(chunks):
        raise ValueError(
            "Chunk count and FAISS index size do not match."
        )

    print("\n========== RETRIEVAL CONFIGURATION ==========")
    print(f"Total chunks: {len(chunks)}")
    print(f"Indexed vectors: {index.ntotal}")
    print(f"Vector dimensions: {index.d}")
    print(f"Top-K: {TOP_K}")
    print(f"Similarity threshold: {MIN_SIMILARITY_SCORE}")

    model = SentenceTransformer(MODEL_NAME)

    query = input(
        "\nAsk a question about banking: "
    )

    results = retrieve(
        query,
        model,
        index,
        chunks
    )

    relevant_results = [
        result
        for result in results
        if result["score"] >= MIN_SIMILARITY_SCORE
    ]

    print("\n========== SIMILARITY SCORES ==========")

    for result in results:

        status = (
            "ACCEPTED"
            if result["score"] >= MIN_SIMILARITY_SCORE
            else "REJECTED"
        )

        print(
            f"{result['chunk_id']} | "
            f"{result['score']:.4f} | "
            f"{status}"
        )

    if not relevant_results:
        print(
            "\nI couldn't find relevant information "
            "in the provided documents."
        )
        return

    print("\n========== RETRIEVED CHUNKS ==========")

    for rank, result in enumerate(
        relevant_results,
        start=1
    ):

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Text:\n{result['text']}")


if __name__ == "__main__":
    main()