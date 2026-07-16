from embeddings import EmbeddingGenerator
from qdrant_db import QdrantDB


def main():

    query = input("Enter your query: ")

    embedder = EmbeddingGenerator()

    query_vector = embedder.generate_embeddings([query])[0]

    db = QdrantDB()

    results = db.search(query_vector)
    if not results:
        print("No matching documents found.")
        return

    print("\nTop Results\n")

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("-" * 50)

        payload = result.payload

        print("Source :", payload.get("source"))
        print("Page   :", payload.get("page"))
        print("Score  :", result.score)

        text = payload.get("text")

        text = payload.get("text", "")
        print(text[:400])


if __name__ == "__main__":
    main()