# Gray Books Archive

Research Admiral Nimitz’s Pacific Fleet Command Summary through a React chat interface. FastAPI reuses the CPU-optimized Gray Books retrieval pipeline and local Qdrant embeddings. Ollama generates answers from retrieved excerpts, and the interface shows the volume, page, Oahu date, and text behind each response.

## Local development

Use Python 3.14, Node.js 22.12+ or 24, and a running Ollama server with `llama3.1:8b` installed. The API uses the index at `data/qdrant_gray_books` relative to this project. It expects the 768-dimensional `BAAI/bge-base-en-v1.5` collection named `navy_gray_books`. Git ignores the index directory, so transfer it separately when deploying from a checkout.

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

Open `http://localhost:5173`. Vite proxies `/api` to the Python backend. The first question loads the retrieval models and downloads any missing FastEmbed weights. Local Qdrant requires a writable index directory and one process per index. Run Uvicorn with a single worker.

| Environment variable | Default |
| --- | --- |
| `GRAYBOOK_QDRANT_PATH` | `data/qdrant_gray_books` inside the project |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` |
| `LLM_MODEL` | `llama3.1:8b` |

## Serve the built app

Run `npm run build` in `frontend`, then start Uvicorn using the command above. FastAPI serves the built frontend and API together at `http://127.0.0.1:8000`.

## Chat API

`POST /api/chat` accepts a question, optional filters, and up to two previous question/answer pairs for follow-up context. The browser keeps the conversation in memory until you start a new chat or reload. Open `/docs` for the request and response schemas. `GET /api/health` reports API liveness.

```bash
curl -sS http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What did the Gray Books report about the Battle of Midway?","filters":{"volume":1}}'
```

Volume and year filters are available in the chat UI. The API also supports `date_from`, `date_to`, `theater`, and `entry_type`. Existing inline commands work in either interface. For example, `What was reported about Kiska? /vol 4 /year 1943` limits the passages used for the answer. Inline commands take precedence over matching filter fields. Date filters only match passages with an indexed `iso_date`, which some OCR passages lack.

The corpus is available from the [U.S. Naval War College Archives](https://www.usnwcarchives.org/repositories/2/digital_objects/22) and the [American Naval Records Society](https://www.ibiblio.org/anrs/graybook.html). The collection photo shows the USS *Enterprise* in June 1941 and is a public-domain U.S. Navy photograph. [Photo record 80-G-K-14254](https://commons.wikimedia.org/wiki/File:USS_Enterprise_(CV-6)_underway_in_the_Pacific_Ocean,_in_June_1941_(80-G-K-14254).jpg)
