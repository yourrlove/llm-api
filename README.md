<p align="center">
  <img src="assets/card.svg" alt="llm-api — LLM retrieval API" width="100%">
</p>

# llm-api

Flask REST API for a custom LLM application: retrieve assets (images, audio, video,
PDFs, news) and generate articles from a vector store, built with
[LlamaIndex](https://www.llamaindex.ai/) and Hugging Face models.

## Endpoints

| Method & path | Purpose |
|---|---|
| `GET /ai/v1/llm/assets/<query>` | Retrieve assets matching a natural-language query (e.g. "Give me some images about panda") |
| `GET /ai/v1/llm/articles/<query>` | Generate content from news/documents in the vector store (e.g. "Write a 500-word essay about ...") |
| `GET /ai/v1/llm/data?data_folder_name=...` | Upload a data folder into the vector index (files are classified by name prefix: document, image, audio, video) |

Queries can be in English, Korean or Vietnamese — `deep_translator` and
`detectlanguage` are used in the pipeline. The API is exposed publicly through ngrok
when run via `run.py`.

## Tech stack

Python · Flask + Flask-RESTful · LlamaIndex (`llama-index-llms-huggingface`,
`llama-index-embeddings-huggingface`) · vector stores: Weaviate, Elasticsearch,
Pinecone · Hugging Face Hub · `sentence-transformers` · `deep_translator` ·
`detectlanguage` · pandas · ngrok

## Project layout

```
run.py                     app entry point (starts Flask on :5000 and opens an ngrok tunnel)
enviroment.env             environment variables (API keys) — committed; replace with your own
requirements.txt
app/
  __init__.py              create_app(), index mapping (doc-index, img-index, au-index, vid-index)
  api/routes.py            API routes
  models/model.py          model definitions
  services/                retrieve_assets.py, generate_text.py
  utils/                   data_reader.py, node_postprocessors.py, prompt_templates.py
  database/                vector index setup and data/ (llm_analyze_data)
  pipeline_storage/        LlamaIndex pipeline persistence
test.py
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# set your keys in enviroment.env (Hugging Face / vector store / ngrok)
python run.py
```

The server listens on port 5000; `run.py` prints the public ngrok URL on startup.
Use `test.py` to exercise the endpoints.

## Notes

- `enviroment.env` is committed in the repository. Rotate any real keys in it and
  keep secrets out of git.
- The endpoint examples in older notes point at the original demo host; replace it
  with your own ngrok/host URL.

## License

MIT
