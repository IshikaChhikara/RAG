from pathlib import Path
import re

from chunking import TextChunker
from embeddings import EmbeddingGenerator
from qdrant_db import QdrantDB


ROOT = Path("../non_scanned/data/cleaned")

chunker = TextChunker(chunk_size=500, overlap=100)
embedder = EmbeddingGenerator()
db = QdrantDB()

all_chunks = []
all_payloads = []


for folder in ROOT.iterdir():

    if not folder.is_dir():
        continue

    text_file = folder / "text.txt"

    if not text_file.exists():
        continue

    print(f"Reading {folder.name}")
    db.delete_by_source(folder.name)

    text = text_file.read_text(encoding="utf-8")

    pages = re.split(r"PAGE\s+\d+", text)

    page_number = 1

    for page in pages:

        page = page.strip()

        if not page:
            continue

        chunks = chunker.chunk_text(page)

        for chunk in chunks:

            all_chunks.append(chunk)

            all_payloads.append(
                {
                    "source": folder.name,
                    "page": page_number,
                    "text": chunk
                }
            )

        page_number += 1


print(f"\nTotal Chunks: {len(all_chunks)}")

all_embeddings = []

batch_size = 200

for i in range(0, len(all_chunks), batch_size):

    print(f"Embedding batch {i//batch_size + 1}")

    batch = all_chunks[i:i+batch_size]

    print(f"Embedding batch {i//batch_size + 1} started...")
    vectors = embedder.generate_embeddings(batch)
    print(f"Embedding batch {i//batch_size + 1} completed.")

    all_embeddings.extend(vectors)

print("Embeddings generated.")

db.create_collection(vector_size=len(all_embeddings[0]))

db.insert(all_embeddings, all_payloads)
print("Ingestion Completed Successfully!")
