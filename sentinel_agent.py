import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from groq import Groq
import json
import os

app = FastAPI(title="Sentinel Agent — Master Orchestrator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Service URLs ───────────────────────────────────────────
GUARD_URL    = "http://localhost:8004/inspect"
NLP_URL      = "http://localhost:8001/tag-text/"
ROUTER_URL   = "http://localhost:8000/route"
EXPLAIN_URL  = "http://localhost:8005/explain"
RAG_URL      = "http://localhost:8003/query"
LORA_URL     = "http://localhost:8002/generate/"

# ── Groq fallback for general queries ─────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
groq_client  = Groq(api_key=GROQ_API_KEY)

# ── Audit log ──────────────────────────────────────────────
LOG_FILE = r"C:\Sentinel\logs\agent_audit.jsonl"

def write_audit_log(entry: dict):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

# ── Schemas ────────────────────────────────────────────────
class AgentRequest(BaseModel):
    query: str
    session_id: str = "default"

class AgentResponse(BaseModel):
    query: str
    answer: str
    selected_model: str
    confidence: float
    confidence_level: str
    used_rag: bool
    threat_level: str
    reasoning_trace: list
    pipeline_steps: list
    timestamp: str
    session_id: str

# ── Service callers ────────────────────────────────────────
def call_guard(query: str, session_id: str) -> dict:
    r = requests.post(GUARD_URL, json={"query": query, "session_id": session_id}, timeout=10)
    if r.status_code == 403:
        detail = r.json().get("detail", {})
        raise HTTPException(status_code=403, detail={
            "message": "Query blocked by Sentinel Guard",
            "threat_level": detail.get("threat_level", "HIGH"),
            "reason": detail.get("reason", "Adversarial input detected")
        })
    r.raise_for_status()
    return r.json()

def call_nlp_tagger(query: str) -> dict:
    r = requests.post(NLP_URL, json={"text": query}, timeout=10)
    r.raise_for_status()
    return r.json()

def call_router(query: str) -> dict:
    r = requests.post(ROUTER_URL, json={"query": query}, timeout=10)
    r.raise_for_status()
    return r.json()

def call_explain(query: str, selected_model: str, session_id: str) -> dict:
    r = requests.post(EXPLAIN_URL, json={
        "query": query,
        "selected_model": selected_model,
        "session_id": session_id
    }, timeout=10)
    r.raise_for_status()
    return r.json()

def call_rag(query: str) -> dict:
    r = requests.post(RAG_URL, json={"query": query}, timeout=30)
    r.raise_for_status()
    return r.json()

def call_lora(query: str) -> dict:
    r = requests.post(LORA_URL, json={"prompt": query}, timeout=60)
    r.raise_for_status()
    return r.json()

def call_groq_general(query: str) -> str:
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful general-purpose assistant."},
            {"role": "user", "content": query}
        ],
        max_tokens=1024,
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()

# ── Endpoints ──────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "Sentinel Agent — Master Orchestrator",
        "status": "running",
        "endpoints": ["/healthcheck", "/ask", "/audit-log"]
    }

@app.get("/healthcheck")
def healthcheck():
    services = {
        "guard":   GUARD_URL.replace("/inspect", "/healthcheck"),
        "nlp":     NLP_URL.replace("/tag-text/", "/health"),
        "router":  ROUTER_URL.replace("/route", "/health"),
        "explain": EXPLAIN_URL.replace("/explain", "/healthcheck"),
        "rag":     RAG_URL.replace("/query", "/healthcheck"),
        "lora":    LORA_URL.replace("/generate/", "/healthcheck"),
    }
    results = {}
    for name, url in services.items():
        try:
            r = requests.get(url, timeout=3)
            results[name] = "ok" if r.status_code == 200 else "degraded"
        except Exception:
            results[name] = "unreachable"
    overall = "ok" if all(v == "ok" for v in results.values()) else "degraded"
    return {"status": overall, "services": results}

@app.post("/ask", response_model=AgentResponse)
def ask(request: AgentRequest):
    query      = request.query.strip()
    session_id = request.session_id
    pipeline_steps = []
    timestamp  = datetime.utcnow().isoformat()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    pipeline_steps.append("Step 1: Sentinel Guard — threat detection")
    guard_result = call_guard(query, session_id)
    threat_level = guard_result.get("threat_level", "SAFE")
    pipeline_steps.append(f"         → Threat level: {threat_level} (score: {guard_result.get('threat_score', 0)})")

    pipeline_steps.append("Step 2: NLP Tagger — entity extraction")
    try:
        nlp_result = call_nlp_tagger(query)
        entities = nlp_result.get("entities", [])
        pipeline_steps.append(f"         → Entities found: {entities}")
    except Exception:
        pipeline_steps.append("         → NLP tagger unavailable, continuing without entities")
        entities = []

    pipeline_steps.append("Step 3: PPO RL Router — model selection")
    router_result  = call_router(query)
    selected_model = router_result.get("selected_model", "Claude (general)")
    pipeline_steps.append(f"         → Selected: {selected_model}")

    pipeline_steps.append("Step 4: Sentinel Explain — routing rationale")
    explain_result = call_explain(query, selected_model, session_id)
    confidence     = explain_result.get("selected_confidence", 0.0)
    conf_level     = explain_result.get("confidence_level", "LOW")
    reasoning      = explain_result.get("reasoning_trace", [])
    pipeline_steps.append(f"         → Confidence: {confidence} ({conf_level})")

    pipeline_steps.append(f"Step 5: Model execution — {selected_model}")
    answer   = ""
    used_rag = False

    if selected_model == "RAG + Claude (medical)":
        rag_result = call_rag(query)
        answer   = rag_result.get("answer", "No answer returned from RAG service")
        used_rag = rag_result.get("used_rag", False)
        pipeline_steps.append(f"         → RAG grounding: {used_rag}")

    elif selected_model == "TinyLLaMA (education)":
        lora_result = call_lora(query)
        raw = lora_result.get("response", "")
        if "### Response:" in raw:
            answer = raw.split("### Response:")[-1].strip()
        else:
            answer = raw
        pipeline_steps.append(f"         → LoRA model responded on device: {lora_result.get('device', 'unknown')}")

    else:
        answer = call_groq_general(query)
        pipeline_steps.append("         → Groq LLaMA3 general response generated")

    pipeline_steps.append("Step 6: Response assembled and returned to user")

    write_audit_log({
        "timestamp":        timestamp,
        "session_id":       session_id,
        "query":            query,
        "selected_model":   selected_model,
        "confidence":       confidence,
        "confidence_level": conf_level,
        "threat_level":     threat_level,
        "used_rag":         used_rag,
        "answer_preview":   answer[:200],
        "pipeline_steps":   pipeline_steps
    })

    return AgentResponse(
        query=query,
        answer=answer,
        selected_model=selected_model,
        confidence=confidence,
        confidence_level=conf_level,
        used_rag=used_rag,
        threat_level=threat_level,
        reasoning_trace=reasoning,
        pipeline_steps=pipeline_steps,
        timestamp=timestamp,
        session_id=session_id
    )

@app.get("/audit-log")
def get_audit_log(last_n: int = 10):
    if not os.path.exists(LOG_FILE):
        return {"entries": [], "message": "No audit log found yet"}
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()
    entries = [json.loads(l) for l in lines[-last_n:]]
    return {"total_logged": len(lines), "showing_last": last_n, "entries": entries}
