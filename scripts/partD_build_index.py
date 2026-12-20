import json
import shutil
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "help_center.json"
STORE_PATH = ROOT / "chroma_store"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 300


def recursive_split(text, chunk_size=CHUNK_SIZE):
    """Small recursive character splitter for short policy documents."""
    if len(text) <= chunk_size:
        return [text]

    for separator in ["\n\n", "\n", ". ", " "]:
        pieces = text.split(separator)
        chunks = []
        current = ""

        for piece in pieces:
            candidate = piece if not current else current + separator + piece

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = piece

        if current:
            chunks.append(current)

        if all(len(chunk) <= chunk_size for chunk in chunks):
            return chunks

    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        policies = json.load(file)

    documents, ids, metadatas = [], [], []
    chunk_counts = []

    for policy in policies:
        doc_id = policy["doc_id"]
        text = policy["text"]
        indexed_text = f"{doc_id}: {text}"

        chunks = recursive_split(indexed_text)
        chunk_counts.append(len(chunks))

        for chunk_number, chunk in enumerate(chunks):
            documents.append(chunk)
            ids.append(f"{doc_id}_{chunk_number}")
            metadatas.append({
                "doc_id": doc_id,
                "category": doc_id.split("-")[1][:2]
            })

    assert len(policies) == 18
    assert max(chunk_counts) == 1, "At least one policy was split into multiple chunks."

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        documents,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    assert embeddings.shape[1] == 384
    assert all(abs(float((row ** 2).sum()) ** 0.5 - 1.0) < 1e-6
               for row in embeddings)

    if STORE_PATH.exists():
        shutil.rmtree(STORE_PATH)

    client = chromadb.PersistentClient(path=str(STORE_PATH))
    collection = client.create_collection(
        name="zomato_policies",
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    print("Index rebuilt successfully.")
    print(f"Original policy documents: {len(policies)}")
    print(f"Indexed chunks: {len(documents)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Documents with one chunk: {sum(n == 1 for n in chunk_counts)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Chroma collection count: {collection.count()}")


if __name__ == "__main__":
    main()