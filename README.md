# Gray Books Archive

Research Admiral Nimitz’s Pacific Fleet Command Summary through direct archive search or a chat interface. FastAPI reuses the CPU-optimized Gray Books retrieval pipeline and local Qdrant embeddings. Both views display excerpts with their volume, page, and Oahu date. The chat uses Ollama to generate answers from those excerpts.

## Local development

Use Python 3.14 and Node.js 22.12+ or 24. For chat, run Ollama with `llama3.1:8b` installed. The API uses the index at `data/qdrant_gray_books` relative to this project. It expects the 768-dimensional `BAAI/bge-base-en-v1.5` collection named `navy_gray_books`. Git ignores the index directory, so transfer it separately when deploying from a checkout.

From the project root, install and start the backend.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal, start the React development server.

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` to the Python backend. The first search or question loads the retrieval models and downloads any missing FastEmbed weights. Local Qdrant requires a writable index directory and one process per index. Run Uvicorn with a single worker.

| Environment variable | Default |
| --- | --- |
| `GRAYBOOK_QDRANT_PATH` | `data/qdrant_gray_books` inside the project |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` |
| `LLM_MODEL` | `llama3.1:8b` |

## Serve the built app

Run `npm run build` in `frontend`, then start Uvicorn using the command above. FastAPI serves the built frontend and API together at `http://127.0.0.1:8000`.

## Archive search

Open **Search** or visit `/search` to read ranked passages with optional volume, year, and record type filters. Search combines dense embeddings with BM25 keyword matching and reranks the results locally. It works independently of Ollama.

**View page image** opens the matching scan in a dialog over the search results. The scans in `data/Final_images` are served by `GET /api/page-images/{volume}/{page_number}`. The extracted OCR files are stored in `data/All_text` and served as plain text at `GET /api/pages/{volume}/{page_number}`.

The Search page defaults to 10 results and offers larger limits up to 100. Each excerpt shows its reranker relevance score. Higher scores rank first within the same search.

`POST /api/search` accepts a `query`, optional `filters`, and a `limit` from 1 to 100, defaulting to 10. The API also accepts `date_from`, `date_to`, and `theater` filters.

```bash
curl -sS http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Task Force 16 at Midway","filters":{"volume":1},"limit":5}'
```

## Chat API

`POST /api/chat` accepts a question, optional filters, and up to two previous question/answer pairs for follow-up context. The browser keeps the conversation in memory until you start a new chat or reload. Open `/docs` for the request and response schemas. `GET /api/health` reports API liveness.

Under **Gray Book excerpts**, expand a source and select **View page image** to open the matching scan in the chat.

```bash
curl -sS http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What did the Gray Books report about the Battle of Midway?","filters":{"volume":1}}'
```

Volume and year filters are available in the chat UI. The API also supports `date_from`, `date_to`, `theater`, and `entry_type`. Existing inline commands work in either interface. For example, `What was reported about Kiska? /vol 4 /year 1943` limits the passages used for the answer. Inline commands take precedence over matching filter fields. Date filters only match passages with an indexed `iso_date`, which some OCR passages lack.

The corpus is available from the [U.S. Naval War College Archives](https://www.usnwcarchives.org/repositories/2/digital_objects/22) and the [American Naval Records Society](https://www.ibiblio.org/anrs/graybook.html). The collection photo shows the USS *Enterprise* in June 1941 and is a public-domain U.S. Navy photograph. [Photo record 80-G-K-14254](https://commons.wikimedia.org/wiki/File:USS_Enterprise_(CV-6)_underway_in_the_Pacific_Ocean,_in_June_1941_(80-G-K-14254).jpg)
