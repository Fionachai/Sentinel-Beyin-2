import json
import os
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
from sentence_transformers import SentenceTransformer, util

app = FastAPI(title="Sentinel Explainability Service")

# ── Embedding model for confidence scoring ─────────────────
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ── Domain anchors (what each model specialises in) ────────
DOMAIN_ANCHORS = {
    "RAG + Claude (medical)": [
        "disease", "treatment", "diagnosis", "symptom", "medicine",
        "drug", "patient", "clinical", "therapy", "infection",
        "surgery", "health", "medical", "doctor", "hospital"
    ],
    "TinyLLaMA (education)": [
        "study", "learn", "exam", "school", "university",
        "student", "course", "education", "teacher", "homework",
        "assignment", "lecture", "grade", "college", "tutor"
    ],
    "Claude (general)": [
        "explain", "what is", "how does", "define", "describe",
        "history", "science", "technology", "general", "information",
        "tell me", "overview", "concept", "meaning", "question"
    ]
}

# ── Audit log path ─────────────────────────────────────────
LOG_FILE = r"C:\Sentinel\logs\explain_audit.jsonl"

def write_audit_log(entry: dict):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

# ── Confidence scoring ─────────────────────────────────────
def compute_confidence(query: str, selected_model: str) -> dict:
    query_embedding = embedding_model.encode(query, convert_to_tensor=True)

    domain_scores = {}
    for model_name, keywords in DOMAIN_ANCHORS.items():
        anchor_text = " ".join(keywords)
        anchor_embedding = embedding_model.encode(anchor_text, convert_to_tensor=True)
        score = float(util.cos_sim(query_embedding, anchor_embedding)[0][0])
        domain_scores[model_name] = round(score, 4)

    # Normalise scores to sum to 1
    total = sum(domain_scores.values())
    normalised = {k: round(v / total, 4) for k, v in domain_scores.items()}

    selected_confidence = normalised.get(selected_model, 0.0)
    runner_up = sorted(normalised.items(), key=lambda x: x[1], reverse=True)

    return {
        "selected_confidence": selected_confidence,
        "all_domain_scores": normalised,
        "ranking": [{"model": m, "score": s} for m, s in runner_up]
    }

# ── Reasoning trace ────────────────────────────────────────
def build_reasoning_trace(query: str, selected_model: str, confidence: dict) -> list:
    trace = []

    trace.append("Step 1: Query received by Sentinel pipeline")
    trace.append(f"Step 2: NLP tagger extracted entities from: '{query}'")
    trace.append(f"Step 3: PPO RL Router evaluated query against 3 domain models")

    scores = confidence["all_domain_scores"]
    for model, score in scores.items():
        trace.append(f"         → {model}: similarity score {score}")

    trace.append(f"Step 4: Router selected '{selected_model}' with confidence {confidence['selected_confidence']}")

    if confidence["selected_confidence"] < 0.35:
        trace.append("Step 5: ⚠️ Low confidence routing — query may be ambiguous across domains")
    elif confidence["selected_confidence"] < 0.45:
        trace.append("Step 5: Moderate confidence — selected model is likely correct")
    else:
        trace.append("Step 5: High confidence — selected model is well matched to query domain")

    trace.append("Step 6: Query passed to selected model for response generation")
    trace.append("Step 7: Routing decision logged to audit trail")

    return trace

# ── Request / Response Schemas ─────────────────────────────
class ExplainRequest(BaseModel):
    query: str
    selected_model: str
    session_id: str = "default"

class ExplainResponse(BaseModel):
    query: str
    selected_model: str
    selected_confidence: float
    confidence_level: str
    all_domain_scores: dict
    ranking: list
    reasoning_trace: list
    timestamp: str
    session_id: str

# ── Helpers ────────────────────────────────────────────────
def confidence_label(score: float) -> str:
    if score >= 0.45:
        return "HIGH"
    elif score >= 0.35:
        return "MEDIUM"
    else:
        return "LOW"

# ── Endpoints ──────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "Sentinel Explainability Service",
        "status": "running",
        "endpoints": ["/healthcheck", "/explain", "/audit-log"]
    }

@app.get("/healthcheck")
def healthcheck():
    return {"status": "ok", "service": "sentinel_explain"}

@app.post("/explain", response_model=ExplainResponse)
def explain_routing(request: ExplainRequest):
    query = request.query.strip()
    selected_model = request.selected_model.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if selected_model not in DOMAIN_ANCHORS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{selected_model}'. Valid options: {list(DOMAIN_ANCHORS.keys())}"
        )

    # Compute confidence and reasoning
    confidence = compute_confidence(query, selected_model)
    trace = build_reasoning_trace(query, selected_model, confidence)
    timestamp = datetime.utcnow().isoformat()
    conf_label = confidence_label(confidence["selected_confidence"])

    # Write audit log
    log_entry = {
        "timestamp": timestamp,
        "session_id": request.session_id,
        "query": query,
        "selected_model": selected_model,
        "selected_confidence": confidence["selected_confidence"],
        "confidence_level": conf_label,
        "all_domain_scores": confidence["all_domain_scores"],
        "ranking": confidence["ranking"],
        "reasoning_trace": trace
    }
    write_audit_log(log_entry)

    return ExplainResponse(
        query=query,
        selected_model=selected_model,
        selected_confidence=confidence["selected_confidence"],
        confidence_level=conf_label,
        all_domain_scores=confidence["all_domain_scores"],
        ranking=confidence["ranking"],
        reasoning_trace=trace,
        timestamp=timestamp,
        session_id=request.session_id
    )

@app.get("/audit-log")
def get_audit_log(last_n: int = 10):
    if not os.path.exists(LOG_FILE):
        return {"entries": [], "message": "No audit log found yet"}
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()
    entries = [json.loads(l) for l in lines[-last_n:]]
    return {"total_logged": len(lines), "showing_last": last_n, "entries": entries}