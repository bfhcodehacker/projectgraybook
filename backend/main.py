import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .rag import ArchiveUnavailable, GrayBooksRag, ModelUnavailable, parse_question
from .schemas import ChatRequest, ChatResponse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = PROJECT_ROOT / "data/qdrant_gray_books"


@asynccontextmanager
async def lifespan(app: FastAPI):
    rag = GrayBooksRag(
        index_path=Path(os.environ.get("GRAYBOOK_QDRANT_PATH", DEFAULT_INDEX)).expanduser(),
        ollama_host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        model=os.environ.get("LLM_MODEL", "llama3.1:8b"),
    )
    app.state.rag = rag
    try:
        yield
    finally:
        rag.close()


app = FastAPI(title="Gray Books Archive", lifespan=lifespan)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        question, filters = parse_question(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        return request.app.state.rag.ask(payload, question, filters)
    except (ArchiveUnavailable, ModelUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


frontend = PROJECT_ROOT / "frontend/dist"
if frontend.is_dir():
    @app.get("/methodology", include_in_schema=False)
    @app.get("/methodology/", include_in_schema=False)
    def methodology() -> FileResponse:
        return FileResponse(frontend / "index.html", media_type="text/html")

    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
