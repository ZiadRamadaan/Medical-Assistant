from functools import lru_cache

import chromadb

import config

NO_ANSWER = "I don't have enough information in my sources to answer this."
SYSTEM = (
    "You are a medical information assistant. Answer ONLY from the context. "
    "Cite passages like [1]. Do not diagnose or prescribe. "
    f"If the context does not answer the question, reply exactly: {NO_ANSWER}"
)


@lru_cache
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache
def get_collection():
    return chromadb.PersistentClient(path=config.DB_DIR).get_collection(config.COLLECTION)


@lru_cache
def get_llm():
    from transformers import pipeline
    return pipeline("text-generation", model=config.LLM_MODEL, device_map="auto", torch_dtype="auto")


def retrieve(question, top_k=4, source=None):
    vector = get_embedder().encode([question], normalize_embeddings=True).tolist()
    res = get_collection().query(
        query_embeddings=vector, n_results=top_k,
        where={"source": source} if source else None,
    )
    return [
        {"text": t, "distance": d, **m}
        for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def generate(question, chunks):
    context = "\n\n".join(f"[{i}] ({c['source']}) {c['text']}" for i, c in enumerate(chunks, 1))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    out = get_llm()(messages, max_new_tokens=300, do_sample=False)
    return out[0]["generated_text"][-1]["content"].strip()


def ask(question, top_k=4, source=None):
    chunks = [c for c in retrieve(question, top_k, source) if c["distance"] <= config.MAX_DISTANCE]
    if not chunks:
        return {"answer": NO_ANSWER, "chunks": []}
    return {"answer": generate(question, chunks), "chunks": chunks}
