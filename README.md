# 🩺 Medical Assistant

Ask a medical question and get an answer based on trusted text from the MedQuAD dataset, with its sources.

> Educational use only. This is not medical advice.

## Features
- Retrieval-Augmented Generation (RAG): the model is instructed to answer from retrieved passages only
- Says it doesn't know when no passage is close enough
- Filter by source and choose the search depth
- View the passages behind each answer

## How it works
`Streamlit UI → FastAPI → ChromaDB search → Qwen2.5 → Answer + sources`

**Tech stack:** Python, Sentence Transformers (all-MiniLM-L6-v2), ChromaDB, Qwen2.5-1.5B-Instruct, FastAPI, Streamlit

## Results
Retrieval over 34,726 indexed chunks, tested with 8 in-scope and 2 out-of-scope questions:

| Metric | Result |
|---|---|
| Hit@5 | 1.00 |
| MRR@5 | 1.00 |
| Largest distance, in-scope | 0.35 |
| Smallest distance, out-of-scope | 0.82 |

## Run it
Download [MedQuAD](https://www.kaggle.com/datasets/gpreda/medquad) and put `medquad.csv` in `data/`.

```bash
pip install -r requirements.txt
python ingest.py                  # build the index (once)
uvicorn api:app --port 8000       # start the API
streamlit run app.py              # in a second terminal
```

**On Kaggle:** import the notebook from `notebooks/`, add the dataset, enable GPU and Internet, then Run All.

## Project structure
| File | Purpose |
|---|---|
| `config.py` | Settings |
| `ingest.py` | Cleans the data and builds the index |
| `rag.py` | Retrieval and answer generation |
| `api.py` | FastAPI backend |
| `app.py` | Streamlit interface |
| `evaluate.py` | Retrieval evaluation |
| `Dockerfile` | Container for the API (untested) |

## Limitations
- The test set is small and measures retrieval only, not answer correctness.
- The model can still make mistakes, even with sources.
- English only, and the data may be out of date.

## Next steps
- Larger test set with answer quality checks
- Try a stronger language model
