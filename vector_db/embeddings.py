from fastembed import TextEmbedding


class EmbeddingGenerator:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        """
        Initialize FastEmbed model.
        """
        self.model = TextEmbedding(model_name=model_name)

    def generate_embeddings(self, texts):
        """
        Generate embeddings for a list of text chunks.

        Args:
            texts (list[str])

        Returns:
            list[list[float]]
        """
        embeddings = list(self.model.embed(texts))

        return [embedding.tolist() for embedding in embeddings]


if __name__ == "__main__":

    texts = [
        "Artificial Intelligence is changing the world.",
        "Machine Learning is a subset of AI.",
        "Deep Learning uses neural networks."
    ]

    embedder = EmbeddingGenerator()

    vectors = embedder.generate_embeddings(texts)

    print(f"Total Embeddings: {len(vectors)}")
    print(f"Embedding Dimension: {len(vectors[0])}")