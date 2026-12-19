
import json
import faiss

from sentence_transformers import SentenceTransformer
from src.response_validator import (
    validate_response,
    SAFE_FALLBACK,
)
from src.security import prepare_for_llm
from src.retrieval_v1 import (
    BASE_DIR,
    CHUNKS_PATH,
    INDEX_PATH,
    MODEL_NAME,
    TOP_K,
    MIN_SIMILARITY_SCORE,
    retrieve,
)
from src.prompt_builder import build_prompt
from src.llm_client import generate_answer


def load_resources():
    """Load FAISS index, chunks, and embedding model."""

    if not CHUNKS_PATH.exists() or not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Missing chunks or FAISS index."
        )

    chunks = json.loads(
        CHUNKS_PATH.read_text(encoding="utf-8")
    )

    index = faiss.read_index(str(INDEX_PATH))

    if not chunks or index.ntotal != len(chunks):
        raise ValueError(
            "Chunk count and FAISS index size do not match."
        )

    model = SentenceTransformer(MODEL_NAME)

    return model, index, chunks


def build_rag_prompt(question, model, index, chunks):
    """Retrieve real document chunks and build the prompt."""

    safe_question = prepare_for_llm(question)

    # Search FAISS vector database
    results = retrieve(
        safe_question,
        model,
        index,
        chunks,
    )

    # Apply similarity threshold
    relevant_results = [
        result
        for result in results
        if result["score"] >= MIN_SIMILARITY_SCORE
    ]

    print("\nRetrieval Results:")

    for result in results:
        status = (
            "ACCEPTED"
            if result["score"] >= MIN_SIMILARITY_SCORE
            else "REJECTED"
        )

        print(
            f"{result['chunk_id']} | "
            f"Score: {result['score']:.4f} | "
            f"{status}"
        )

    if not relevant_results:
        return None, []

    # Extract actual text returned by FAISS retrieval
    context_chunks = [
        (
            f"Source: {result['source']}\n"
            f"Page: {result.get('page', 'Unknown')}\n"
            f"Chunk ID: {result['chunk_id']}\n"
            f"Content: {result['text']}"
        )
        for result in relevant_results
    ]

    # Build prompt using actual retrieved context
    prompt = build_prompt(
        question=safe_question,
        context_chunks=context_chunks,
    )

    return prompt, relevant_results

def generate_rag_answer(question, model, index, chunks):
    """Retrieve context, generate and validate an LLM answer."""

    prompt, results = build_rag_prompt(
        question,
        model,
        index,
        chunks,
    )

    # Skip LLM when no relevant context exists.
    if prompt is None:
        return SAFE_FALLBACK, []

    # Generate answer using Gemini.
    answer = generate_answer(prompt)

    # Validate the generated answer.
    is_valid, reason = validate_response(
        answer,
        results,
    )

    print("\n========== RESPONSE VALIDATION ==========")
    print(f"Status: {'PASSED' if is_valid else 'FAILED'}")
    print(f"Reason: {reason}")

    # Block invalid responses.
    if not is_valid:
        return SAFE_FALLBACK, []

    return answer, results
def main():
    model, index, chunks = load_resources()

    question = input(
        "\nAsk a question about the bank policy: "
    )

    answer, results = generate_rag_answer(
        question,
        model,
        index,
        chunks,
    )

    print("\n========== RETRIEVED SOURCES ==========")

    for result in results:
        print(f"\nChunk ID: {result['chunk_id']}")
        print(f"Source: {result['source']}")
        print(f"Page: {result.get('page', 'Unknown')}")
        print(f"Score: {result['score']:.4f}")

    print("\n========== FINAL AI ANSWER ==========\n")
    print(answer)

if __name__ == "__main__":
    main()
