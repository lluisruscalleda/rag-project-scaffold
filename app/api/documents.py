"""Document upload / reindex endpoints."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.ingestion import load_corpus, load_path
from app.vectorstore import get_vector_store

router = APIRouter(prefix="/documents", tags=["documents"])


class ReindexRequest(BaseModel):
    include_help: bool = True
    include_pdfs: bool = True
    paths: list[str] | None = None


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    detail: str = ""


class ImportHelpRequest(BaseModel):
    path: str | None = Field(
        default=None,
        description="Optional path to a help.json file or directory; defaults to HELP_JSON_DIR",
    )


@router.post("/upload", response_model=IngestResponse)
async def upload_document(
    file: UploadFile = File(...),
    doc_type: str | None = None,
) -> IngestResponse:
    settings = get_settings()
    corpus_dir = Path(settings.corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    if not file.filename:
        raise HTTPException(status_code=400, detail="filename required")

    dest = corpus_dir / Path(file.filename).name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        docs = load_path(dest, doc_type_hint=doc_type)
        chunks = get_vector_store().upsert_documents(docs)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        documents=len(docs),
        chunks=chunks,
        detail=f"Indexed {dest.name}",
    )


@router.post("/reindex", response_model=IngestResponse)
def reindex(body: ReindexRequest | None = None) -> IngestResponse:
    body = body or ReindexRequest()
    paths = [Path(p) for p in body.paths] if body.paths else None
    try:
        docs = load_corpus(
            paths,
            include_help=body.include_help,
            include_pdfs=body.include_pdfs,
        )
        store = get_vector_store()
        if paths is None:
            store.clear()
        chunks = store.upsert_documents(docs)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        documents=len(docs),
        chunks=chunks,
        detail="Corpus reindexed",
    )


@router.post("/import-help", response_model=IngestResponse)
def import_help(body: ImportHelpRequest | None = None) -> IngestResponse:
    settings = get_settings()
    body = body or ImportHelpRequest()
    target = Path(body.path) if body.path else Path(settings.help_json_dir)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {target}")

    files: list[Path]
    if target.is_dir():
        files = sorted(target.glob("**/*.json"))
    else:
        files = [target]

    docs: list[dict[str, Any]] = []
    for f in files:
        docs.extend(load_path(f))

    chunks = get_vector_store().upsert_documents(docs)
    return IngestResponse(
        documents=len(docs),
        chunks=chunks,
        detail=f"Imported help from {target}",
    )


@router.delete("/{source_name}")
def delete_document(source_name: str) -> dict[str, str]:
    """Best-effort delete by clearing and reindexing without the named file."""
    settings = get_settings()
    corpus_dir = Path(settings.corpus_dir)
    target = corpus_dir / source_name
    if target.exists():
        target.unlink()
        return {"status": "deleted", "path": str(target)}
    raise HTTPException(status_code=404, detail="File not found in corpus_dir")
