import os
from google import genai


class EmbeddingGenerator:

    def __init__(self, model_name="gemini-embedding-001"):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found.")

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate_embeddings(self, texts):
        
        response = self.client.models.embed_content(
            model=self.model_name,
            contents=texts
        )
        embeddings = [e.values for e in response.embeddings]
        
        return embeddings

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