# main.py
import json
from typing import List
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, field_validator
import faiss

import program as engine  # folosește funcțiile din program.py

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(title="SpaceBio AI API")

class QueryModel(BaseModel):
    query: str
    topk: int = 5
    use_local: bool = False  # păstrat pentru compat, dar backendul default e Gemini

class ChatMessageModel(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        role = value.lower()
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        return role

class ChatQueryModel(QueryModel):
    history: List[ChatMessageModel] = []

class SourceModel(BaseModel):
    title: str
    link: str
    score: float

class AnswerModel(BaseModel):
    answer: str
    sources: List[SourceModel]

# Resurse globale
index = None
ids: list[str] = []
texts: list[str] = []
client = None
local_flag = False

@app.on_event("startup")
def startup():
    global index, ids, texts, client, local_flag

    # Alege backendul pentru embeddings întrebării (implicit Gemini)
    local_flag = False
    client = engine.setup_client(use_local=local_flag)
    print("[startup] Backend default =", "Local" if local_flag else "Gemini")

    # verifică indexul (creat cu: python program.py --build)
    if not (engine.INDEX_PATH.exists() and engine.IDS_PATH.exists() and engine.TEXTS_PATH.exists()):
        raise RuntimeError("Index files not found. Build them first with: python program.py --build")

    index = faiss.read_index(str(engine.INDEX_PATH))
    with open(engine.IDS_PATH, "r", encoding="utf-8") as f:
        ids[:] = json.load(f)
    with open(engine.TEXTS_PATH, "r", encoding="utf-8") as f:
        texts[:] = json.load(f)

    if len(ids) != len(texts):
        raise RuntimeError("IDs vs texts length mismatch in cache.")

    print(f"[startup] Index loaded: {len(ids)} docs")

@app.get("/health")
def health():
    ok = index is not None and len(ids) == len(texts) and len(ids) > 0
    return {"ok": ok, "docs": len(ids)}

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("chat.html", {"request": request})

@app.post("/api/ai/query", response_model=AnswerModel)
def ai_query(req: QueryModel):
    try:
        hits = engine.search_semantic(
            req.query, index, ids, texts, local_flag, client, k=max(1, req.topk)
        )

        if client is None:
            answer = "Search-only mode (no generative model configured). See the sources below."
        else:
            answer = engine.answer_from_hits(req.query, hits, texts, client)

        sources = []
        for h in hits:
            title, link = engine._title_and_link_from_doc(texts[h["doc_index"]], h["id"])
            sources.append(SourceModel(title=title, link=link, score=h["score"]))

        return AnswerModel(answer=answer, sources=sources)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ai/chat", response_model=AnswerModel)
def ai_chat(req: ChatQueryModel):
    try:
        hits = engine.search_semantic(
            req.query, index, ids, texts, local_flag, client, k=max(1, req.topk)
        )

        history_payload = [
            {"role": msg.role, "content": msg.content}
            for msg in req.history
        ]

        if client is None:
            answer = "Search-only mode (no generative model configured). See the sources below."
        else:
            answer = engine.answer_from_hits(req.query, hits, texts, client, history=history_payload)

        sources = []
        for h in hits:
            title, link = engine._title_and_link_from_doc(texts[h["doc_index"]], h["id"])
            sources.append(SourceModel(title=title, link=link, score=h["score"]))

        return AnswerModel(answer=answer, sources=sources)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
