# Sentinel AI — Multi-Expert LLM Orchestration

> Intelligent query routing across specialised AI models, with a reinforcement learning router, RAG pipeline, fine-tuned LLMs, and a security guard layer.

---

## Overview

Sentinel is an end-to-end AI orchestration system that automatically routes user queries to the most appropriate expert model. Rather than relying on a single generalist LLM, Sentinel uses a PPO-trained reinforcement learning agent to classify each query and dispatch it to a domain-specific model — with full explainability and adversarial protection at every step.

Built on top of the [Beyin paper](https://ijirt.org/Article?manuscript=178140) (IJIRT178140, REVA University, 2025), Sentinel extends the core RL routing architecture with three new layers: a security guard, an explainability engine, and an agentic orchestrator.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│  Sentinel Guard      │  ← Prompt injection + adversarial detection
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  NLP Tagger          │  ← spaCy entity extraction (port 8001)
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  PPO RL Router       │  ← Sentence-BERT + stable-baselines3 (port 8000)
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Sentinel Explain    │  ← Confidence scoring + audit logging (port 8005)
└─────────────────────┘
    │
    ├──── Medical  ──▶  RAG Service  (FAISS + Groq LLaMA3)   port 8003
    ├──── Education ──▶  LoRA LLM    (TinyLlama fine-tuned)   port 8002
    └──── General  ──▶  Groq LLaMA3 (direct)
    │
    ▼
┌─────────────────────┐
│  Sentinel Agent      │  ← Master orchestrator (port 8006)
└─────────────────────┘
    │
    ▼
  Response + model used + confidence + threat level + reasoning trace
```

---

## Services

| Service | File | Port | Description |
|---|---|---|---|
| NLP Tagger | `query/main.py` | 8001 | spaCy named entity extraction |
| RL Router | `query/api.py` | 8000 | PPO agent with Sentence-BERT embeddings |
| LoRA LLM | `lora/Serve_lora.py` | 8002 | TinyLlama-1.1B fine-tuned on education data |
| RAG Service | `rag/rag_service.py` | 8003 | FAISS vector search + Groq LLaMA3 |
| Sentinel Guard | `sentinel_guard.py` | 8004 | Prompt injection + adversarial detector |
| Sentinel Explain | `sentinel_explain.py` | 8005 | Confidence scoring + reasoning trace |
| Sentinel Agent | `sentinel_agent.py` | 8006 | Master orchestrator — single entry point |

---

## Key Features

- **RL-based routing** — PPO agent trained with Sentence-BERT achieves 92% routing accuracy across medical, education, and general domains
- **RAG pipeline** — FAISS vector index over BioASQ medical corpus, grounded answers via Groq LLaMA3-70B
- **Fine-tuned LLM** — TinyLlama-1.1B with LoRA adapters trained on educational data, served on GPU
- **Security guard** — Pattern-based detection of prompt injection, SQL injection, jailbreak attempts, and sensitive topics with threat scoring (SAFE / LOW / MEDIUM / HIGH)
- **Explainability** — Per-query confidence scores, domain ranking, step-by-step reasoning trace, full JSONL audit log
- **Single endpoint** — One `/ask` call chains all 7 services automatically

---

## Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.1 (for LoRA service)
- Groq API key (free at groq.com)

### Installation

```bash
git clone https://github.com/Fionachai/Sentinel-Beyin-2.git
cd Sentinel-Beyin-2
python -m venv venv
venv\Scripts\activate        # Windows
pip install fastapi uvicorn pydantic spacy sentence-transformers
pip install stable-baselines3 transformers peft faiss-cpu groq
pip install torch --index-url https://download.pytorch.org/whl/cu121
python -m spacy download en_core_web_sm
```

### Environment Variables

Create a `.env` file in the root:

```
GROQ_API_KEY=your_groq_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

### Running All Services

```bash
# Option 1 — One click (Windows)
double-click START_SENTINEL.bat

# Option 2 — Manual
uvicorn query.main:app --port 8001
uvicorn query.api:app --port 8000
uvicorn lora.Serve_lora:app --port 8002
uvicorn rag.rag_service:app --port 8003
uvicorn sentinel_guard:app --port 8004
uvicorn sentinel_explain:app --port 8005
uvicorn sentinel_agent:app --port 8006
```

### Demo UI

Open `sentinel_dashboard.html` in your browser. Enter your API endpoint URL when prompted.

---

## API Usage

### Single query through full pipeline

```bash
curl -X POST "http://localhost:8006/ask" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the treatment for diabetes?", "session_id": "demo"}'
```

**Response:**
```json
{
  "query": "What is the treatment for diabetes?",
  "answer": "...",
  "selected_model": "RAG + Claude (medical)",
  "confidence": 0.937,
  "confidence_level": "HIGH",
  "used_rag": true,
  "threat_level": "SAFE",
  "reasoning_trace": [...],
  "pipeline_steps": [...]
}
```

---

## Project Structure

```
Sentinel-Beyin-2/
├── query/
│   ├── api.py              # PPO RL Router
│   ├── main.py             # NLP Tagger
│   └── selector.py         # Model selector utilities
├── lora/
│   └── Serve_lora.py       # TinyLlama LoRA serving
├── rag/
│   ├── rag_service.py      # RAG pipeline (FAISS + Groq)
│   ├── rag_api.py          # RAG API wrapper
│   └── claude_rag.py       # Original RAG implementation
├── sentinel_guard.py       # Security guard layer
├── sentinel_explain.py     # Explainability layer
├── sentinel_agent.py       # Master orchestrator
├── sentinel_dashboard.html # Web UI
├── START_SENTINEL.bat      # One-click startup script
└── .gitignore
```

---

## Based On

Babalad, K., Sachdev, J., Chaithali, S.K. (2025). *Beyin: An Integrated Framework for Multi-Expert LLM Orchestration with RL-Based Routing*. IJIRT178140, REVA University.

---

## License

MIT
