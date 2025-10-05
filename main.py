# main.py
import json
from typing import List
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import faiss

import program as engine  # folosește funcțiile din program.py

app = FastAPI(title="SpaceBio AI API")

class QueryModel(BaseModel):
    query: str
    topk: int = 5
    use_local: bool = False  # păstrat pentru compat, dar backendul default e Gemini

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
