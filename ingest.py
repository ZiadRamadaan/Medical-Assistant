import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

import config


def load_data(path):
    df = pd.read_csv(path).dropna(subset=["question", "answer"])
    df = df.drop_duplicates(["question", "answer"]).reset_index(drop=True)
    df["focus_area"] = df["focus_area"].fillna("Unknown")
    return df


def split_words(text, size=140, overlap=30):
    words = text.split()
    for i in range(0, max(len(words) - overlap, 1), size - overlap):
        yield " ".join(words[i:i + size])


def make_chunks(df):
    ids, texts, metas = [], [], []
    for doc_id, r in enumerate(df.itertuples()):
        for n, part in enumerate(split_words(r.answer)):
            ids.append(f"{doc_id}-{n}")
            texts.append(f"Question: {r.question}\nAnswer: {part}")
            metas.append({"doc_id": doc_id, "source": r.source, "focus_area": r.focus_area})
    return ids, texts, metas


def main():
    ids, texts, metas = make_chunks(load_data(config.CSV_PATH))
    model = SentenceTransformer(config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=config.DB_DIR)
    if config.COLLECTION in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION)
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(ids), 500):
        s = slice(i, i + 500)
        vectors = model.encode(texts[s], normalize_embeddings=True).tolist()
        col.add(ids=ids[s], documents=texts[s], metadatas=metas[s], embeddings=vectors)
        print(f"{min(i + 500, len(ids))}/{len(ids)}")


if __name__ == "__main__":
    main()
