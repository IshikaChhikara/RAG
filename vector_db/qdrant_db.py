from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


class QdrantDB:

    def __init__(self, collection_name="documents"):
        self.client = QdrantClient(path="./qdrant_db")
        self.collection_name = collection_name

    def create_collection(self, vector_size):
        collections = self.client.get_collections().collections
        names = [c.name for c in collections]

        if self.collection_name not in names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE
                )
            )
            print("Collection created.")
        else:
            print("Collection already exists.")

    def insert(self, embeddings, payloads):
        points = []

        import uuid
        for embedding, payload in zip(embeddings, payloads):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        print(f"{len(points)} chunks inserted.")
    
    def delete_by_source(self, source):
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        collections = self.client.get_collections().collections
        names = [c.name for c in collections]

        if self.collection_name not in names:
            print("Collection doesn't exist yet. Skipping delete.")
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=source)
                    )
                ]
            )
        )

    def search(self, query_vector, limit=5):
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit
        )
        return results.points


# ---------- Temporary Testing ----------
if __name__ == "__main__":

    from embeddings import EmbeddingGenerator

    texts = [
        "Artificial Intelligence",
        "Machine Learning",
        "Deep Learning"
    ]

    payloads = [
        {"text": "Artificial Intelligence", "source": "test", "page": 1},
        {"text": "Machine Learning", "source": "test", "page": 1},
        {"text": "Deep Learning", "source": "test", "page": 1},
    ]

    embedder = EmbeddingGenerator()
    vectors = embedder.generate_embeddings(texts)

    db = QdrantDB()

    db.create_collection(vector_size=len(vectors[0]))
    db.insert(vectors, payloads)

    query_vector = embedder.generate_embeddings(
        ["What is Artificial Intelligence?"]
    )[0]

    results = db.search(query_vector)

    print("\nSearch Results:\n")

    for result in results:
        print(result.payload)