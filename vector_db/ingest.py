from pathlib import Path
import re
import time
import json

from chunking import TextChunker
from embeddings import EmbeddingGenerator
from qdrant_db import QdrantDB


ROOT = Path("../non_scanned/data/cleaned")

chunker = TextChunker(chunk_size=500, overlap=100)
embedder = EmbeddingGenerator()
db = QdrantDB()
PROGRESS_FILE = "progress.json"

all_chunks = []
all_payloads = []


for folder in ROOT.iterdir():

    if not folder.is_dir():
        continue

    text_file = folder / "text.txt"

    if not text_file.exists():
        continue

    print(f"Reading {folder.name}")
    try:
        if not Path(PROGRESS_FILE).exists():
            db.delete_by_source(folder.name)
    except:
        pass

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

start_batch = 0

if Path(PROGRESS_FILE).exists():
    with open(PROGRESS_FILE, "r") as f:
        start_batch = json.load(f)["batch"]

print(f"Starting from batch {start_batch + 1}")
batch_size = 100

for i in range(start_batch * batch_size, len(all_chunks), batch_size):

    print(f"Embedding batch {i//batch_size + 1}")

    batch = all_chunks[i:i+batch_size]

    print(f"Embedding batch {i//batch_size + 1} started...")
    while True:
        try:
            vectors = embedder.generate_embeddings(batch)
            break
        except Exception as e:
            print(e)
            print("Quota reached. Waiting 60 seconds...")
            time.sleep(60)
             
    payload_batch = all_payloads[i:i+batch_size]
    collections = db.client.get_collections().collections
    names = [c.name for c in collections]

    if db.collection_name not in names:
        db.create_collection(vector_size=len(vectors[0]))

    db.insert(vectors, payload_batch)

    print(f"Embedding batch {i//batch_size + 1} completed.")

    with open(PROGRESS_FILE, "w") as f:
        json.dump({"batch": (i // batch_size) + 1}, f)

if Path(PROGRESS_FILE).exists():
    Path(PROGRESS_FILE).unlink()
print("Ingestion Completed Successfully!")
