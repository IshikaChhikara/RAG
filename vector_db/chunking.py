from typing import List


class TextChunker:
    def __init__(self, chunk_size=500, overlap=100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:

        chunks = []

        start = 0

        while start < len(text):

            end = start + self.chunk_size

            chunks.append(text[start:end])

            start += self.chunk_size - self.overlap

        return chunks


if __name__ == "__main__":

    sample = "Artificial Intelligence is changing the world. " * 100

    chunker = TextChunker()

    chunks = chunker.chunk_text(sample)

    print(len(chunks))

    print(chunks[0])