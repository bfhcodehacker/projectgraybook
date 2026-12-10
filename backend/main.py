import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as PathParameter, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .pages import page_text_path
from .rag import ArchiveUnavailable, GrayBooksRag, ModelUnavailable, parse_question
from .schemas import ChatRequest, ChatResponse, SearchRequest, SearchResponse, SearchResult, Source


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = PROJECT_ROOT / "data/qdrant_gray_books"
PAGE_IMAGES = PROJECT_ROOT / "data/Final_images"
PAGE_IMAGE_TYPES = {".jpg": "image/jpeg", ".png": "image/png"}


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


def page_image_path(volume: int, page_number: int) -> Path | None:
    stem = PAGE_IMAGES / f"Vol{volume}" / f"vol{volume}-{page_number:03d}"
    for suffix in PAGE_IMAGE_TYPES:
        path = stem.with_suffix(suffix)
        if path.is_file():
            return path
    return None


def source_image_url(request: Request, source: Source) -> str | None:
    if page_image_path(source.volume, source.page_number) is None:
        return None
    return request.url_for("page_image", volume=source.volume, page_number=source.page_number).path


@app.get("/api/pages/{volume}/{page_number}", response_class=PlainTextResponse)
def extracted_page(
    volume: Annotated[int, PathParameter(ge=1, le=8)],
    page_number: Annotated[int, PathParameter(ge=0)],
) -> FileResponse:
    path = page_text_path(volume, page_number)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No extracted text file was found for this page.")
    return FileResponse(
        path,
        media_type="text/plain",
        filename=path.name,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@app.get("/api/page-images/{volume}/{page_number}", response_class=FileResponse)
def page_image(
    volume: Annotated[int, PathParameter(ge=1, le=8)],
    page_number: Annotated[int, PathParameter(ge=0)],
) -> FileResponse:
    path = page_image_path(volume, page_number)
    if path is None:
        raise HTTPException(status_code=404, detail="No scan was found for this page.")
    return FileResponse(
        path,
        media_type=PAGE_IMAGE_TYPES[path.suffix],
        filename=path.name,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        question, filters = parse_question(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        response = request.app.state.rag.ask(payload, question, filters)
    except (ArchiveUnavailable, ModelUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    for source in response.sources:
        source.page_image_url = source_image_url(request, source)
    return response


@app.post("/api/search", response_model=SearchResponse)
def search(payload: SearchRequest, request: Request) -> SearchResponse:
    try:
        matches = request.app.state.rag.retrieve(
            payload.query,
            payload.filters,
            top_k=payload.limit,
            focus_pearl_harbor=False,
        )
    except ArchiveUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    results = []
    for match in matches:
        excerpt = match["raw_text"].strip()
        if not excerpt:
            continue

        source = Source.from_match(match, excerpt)
        source.page_image_url = source_image_url(request, source)
        page_text_url = None
        if page_text_path(source.volume, source.page_number).is_file():
            page_text_url = request.url_for(
                "extracted_page", volume=source.volume, page_number=source.page_number
            ).path
        results.append(SearchResult(
            **source.model_dump(),
            rerank_score=match["rerank_score"],
            page_text_url=page_text_url,
        ))
    return SearchResponse(query=payload.query, results=results)


frontend = PROJECT_ROOT / "frontend/dist"
if frontend.is_dir():
    @app.get("/methodology", include_in_schema=False)
    @app.get("/methodology/", include_in_schema=False)
    @app.get("/search", include_in_schema=False)
    @app.get("/search/", include_in_schema=False)
    def frontend_page() -> FileResponse:
        return FileResponse(frontend / "index.html", media_type="text/html")

    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
