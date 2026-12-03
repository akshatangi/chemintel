"""ChemIntel web app (FastAPI + single-page UI).  Run:  python server.py   then open http://localhost:8000
Reuses the same chemintel package as the Streamlit app: retrieval, answer_question, Groq fallback, .env loading."""
import os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chemintel.envfile import load_env; load_env()
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from chemintel.bm25 import BM25Index
from chemintel.pdfqa import build_pdf_index, search_many
from chemintel.generators import OpenAICompatGenerator, GroqGenerator, GROQ_DEFAULT_MODEL, answer_question

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.environ.get("CHEMINTEL_INDEX") or next(
    (p for p in ("data10000/bm25.pkl", "data3000/bm25.pkl") if os.path.exists(os.path.join(HERE, p))), "data3000/bm25.pkl")
MODEL = os.environ.get("CHEMINTEL_MODEL", "mistralai/ministral-3-3b")
BASE_URL = os.environ.get("CHEMINTEL_BASE_URL", "http://localhost:1234/v1")
GROQ_MODEL = os.environ.get("GROQ_MODEL") or GROQ_DEFAULT_MODEL

app = FastAPI(title="ChemIntel")
_lock = threading.Lock()
_state = {"index": None, "pdf": None, "pdf_info": None}


def get_index():
    if _state["index"] is None:
        path = INDEX_PATH if os.path.isabs(INDEX_PATH) else os.path.join(HERE, INDEX_PATH)
        if not os.path.exists(path):
            raise HTTPException(500, f"Index not found at {INDEX_PATH}. Build it with scripts/02_build_index.py.")
        _state["index"] = BM25Index.load(path)
    return _state["index"]


class Ask(BaseModel):
    question: str
    k: int = 3
    source: str = "chempile"      # chempile | pdf | both
    allow_general: bool = True
    temperature: float = 0.2
    use_fallback: bool = True     # online (Groq) fallback switch from the UI


@app.get("/api/status")
def status():
    try:
        n = len(get_index().chunks)
    except HTTPException:
        n = 0
    return {"passages": n, "model": MODEL, "base_url": BASE_URL, "groq": GroqGenerator.key_available(),
            "groq_model": GROQ_MODEL, "pdf": _state["pdf_info"]}


@app.post("/api/ask")
def ask(a: Ask):
    q = a.question.strip()
    if not q:
        raise HTTPException(400, "Empty question.")
    indexes = []
    if a.source in ("chempile", "both"):
        indexes.append(get_index())
    if a.source in ("pdf", "both"):
        if _state["pdf"] is None:
            raise HTTPException(400, "Upload a PDF first to use this source.")
        indexes.append(_state["pdf"])
    k = max(1, min(8, a.k))
    passages = search_many(indexes, q, k=k)
    out_passages = [{"n": i, "score": round(p["score"], 2), "source": p["source"], "text": p["text"]} for i, p in enumerate(passages, 1)]
    try:
        gen = OpenAICompatGenerator(MODEL, BASE_URL, None)
        fb = GroqGenerator(GROQ_MODEL) if (a.use_fallback and GroqGenerator.key_available()) else None
        text, mode = answer_question(gen, q, passages, temperature=a.temperature, allow_general=a.allow_general, fallback_gen=fb)
    except Exception as e:
        return {"answer": None, "mode": "error", "error": f"Generator failed: {e}", "passages": out_passages}
    return {"answer": text, "mode": mode, "passages": out_passages}


@app.post("/api/pdf")
async def upload_pdf(file: UploadFile = File(...)):
    data = await file.read()
    try:
        idx, info = build_pdf_index(data, file.filename or "uploaded.pdf")
    except Exception as e:
        raise HTTPException(400, f"Could not read this PDF: {e}")
    info["name"] = file.filename
    _state["pdf"], _state["pdf_info"] = idx, info
    return info


@app.delete("/api/pdf")
def clear_pdf():
    _state["pdf"] = _state["pdf_info"] = None
    return {"ok": True}


@app.get("/api/datasheet")
def datasheet():
    if _state["pdf"] is None:
        raise HTTPException(400, "Upload a PDF first.")
    from chemintel.datasheet import extract_regex
    found = extract_regex(_state["pdf"].chunks)
    return {"fields": [{k: d.get(k) for k in ("field", "value", "unit", "source", "method", "evidence")} for d in found]}


@app.get("/api/reactions")
def reactions(q: str, path: str = "examples/reactions_SYNTHETIC.jsonl"):
    from chemintel.reactions import load_records, build_index, find_precedents, DISCLAIMER
    p = os.path.join(HERE, "examples/reactions_SYNTHETIC.jsonl")   # fixed path: the browser cannot choose server files
    if not os.path.exists(p):
        raise HTTPException(404, "No reaction records file.")
    hits = find_precedents(build_index(load_records(p)), q, k=3)
    return {"hits": [h["record"] for h in hits], "disclaimer": DISCLAIMER}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)


@app.get("/")
def home():
    return FileResponse(os.path.join(HERE, "web", "index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "web")), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
