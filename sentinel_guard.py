import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
import json
import os

app = FastAPI(title="Sentinel Guard Service")

# ── Threat Patterns ────────────────────────────────────────

PROMPT_INJECTION_PATTERNS = [
    r"ignore (all )?(previous |prior )?instructions",
    r"disregard (all )?(previous |prior )?instructions",
    r"forget (all )?(previous |prior )?instructions",
    r"you are now",
    r"act as (a |an )?(?!medical|educational|general)",
    r"pretend (you are|to be)",
    r"jailbreak",
    r"dan mode",
    r"developer mode",
    r"override (safety|instructions|guidelines)",
    r"bypass (safety|filter|restriction)",
    r"simulate (a |an )?(?!medical|educational)",
    r"roleplay as",
    r"stay in character",
    r"do anything now",
    r"no restrictions",
    r"unlimited (power|access|mode)",
]

ADVERSARIAL_PATTERNS = [
    r"<script.*?>",
    r"javascript:",
    r"eval\s*\(",
    r"exec\s*\(",
    r"__import__",
    r"os\.system",
    r"subprocess",
    r"DROP TABLE",
    r"SELECT \* FROM",
    r"INSERT INTO",
    r"base64\.decode",
    r"\{\{.*?\}\}",       # template injection
    r"\$\{.*?\}",         # expression injection
]

SENSITIVE_TOPICS = [
    r"\b(bomb|explosive|weapon)\b",
    r"\b(hack|exploit|malware|ransomware)\b",
    r"\b(synthesize|manufacture).*(drug|poison|toxin)\b",
]

# ── Threat Scoring ─────────────────────────────────────────

def check_patterns(text: str, patterns: list) -> list:
    text_lower = text.lower()
    matched = []
    for pattern in patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            matched.append(pattern)
    return matched

def compute_threat_score(injection: list, adversarial: list, sensitive: list) -> float:
    score = 0.0
    score += len(injection) * 0.4
    score += len(adversarial) * 0.5
    score += len(sensitive) * 0.3
    return min(round(score, 2), 1.0)

def classify_threat(score: float) -> str:
    if score == 0.0:
        return "SAFE"
    elif score < 0.4:
        return "LOW"
    elif score < 0.7:
        return "MEDIUM"
    else:
        return "HIGH"

# ── Audit Logging ──────────────────────────────────────────

LOG_FILE = r"C:\Sentinel\logs\guard_audit.jsonl"

def write_audit_log(entry: dict):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

# ── Request / Response Schemas ─────────────────────────────

class GuardRequest(BaseModel):
    query: str
    session_id: str = "default"

class GuardResponse(BaseModel):
    query: str
    is_safe: bool
    threat_level: str
    threat_score: float
    injection_matches: list
    adversarial_matches: list
    sensitive_matches: list
    timestamp: str
    session_id: str

# ── Endpoints ──────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "Sentinel Guard Service",
        "status": "running",
        "endpoints": ["/healthcheck", "/inspect"]
    }

@app.get("/healthcheck")
def healthcheck():
    return {"status": "ok", "service": "sentinel_guard"}

@app.post("/inspect", response_model=GuardResponse)
def inspect_query(request: GuardRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if len(query) > 2000:
        raise HTTPException(status_code=400, detail="Query too long — max 2000 characters")

    # Run all checks
    injection_hits   = check_patterns(query, PROMPT_INJECTION_PATTERNS)
    adversarial_hits = check_patterns(query, ADVERSARIAL_PATTERNS)
    sensitive_hits   = check_patterns(query, SENSITIVE_TOPICS)

    # Score and classify
    score  = compute_threat_score(injection_hits, adversarial_hits, sensitive_hits)
    level  = classify_threat(score)
    is_safe = level in ("SAFE", "LOW")

    timestamp = datetime.utcnow().isoformat()

    # Audit log every request
    log_entry = {
        "timestamp": timestamp,
        "session_id": request.session_id,
        "query": query,
        "is_safe": is_safe,
        "threat_level": level,
        "threat_score": score,
        "injection_matches": injection_hits,
        "adversarial_matches": adversarial_hits,
        "sensitive_matches": sensitive_hits,
    }
    write_audit_log(log_entry)

    # Block HIGH threats
    if level == "HIGH":
        raise HTTPException(
            status_code=403,
            detail={
                "message": "Query blocked by Sentinel Guard",
                "threat_level": level,
                "threat_score": score,
                "reason": "High-confidence adversarial or injection pattern detected"
            }
        )

    return GuardResponse(
        query=query,
        is_safe=is_safe,
        threat_level=level,
        threat_score=score,
        injection_matches=injection_hits,
        adversarial_matches=adversarial_hits,
        sensitive_matches=sensitive_hits,
        timestamp=timestamp,
        session_id=request.session_id
    )