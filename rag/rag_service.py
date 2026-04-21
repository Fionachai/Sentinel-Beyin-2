import json
import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from groq import Groq
import os

# Initialize FastAPI
app = FastAPI(title="Sentinel RAG Service")

# Load Data
with open(r"C:\Sentinel\rag\12B1_golden.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Load Embedding Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract snippets
snippets = [item["text"] for q in data["questions"] if "snippets" in q for item in q["snippets"]]

# Convert snippets to vector embeddings
embeddings = np.array(embedding_model.encode(snippets)).astype('float32')

# Store in FAISS Index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

print(f"✅ FAISS index built with {len(snippets)} snippets")

# Groq client
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY)

# Request schema
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    min_relevance: float = 0.2

# Retrieve Relevant Text
def retrieve_relevant_text(query: str, top_k: int = 5):
    query_embedding = np.array(embedding_model.encode([query])).astype('float32')
    distances, indices = index.search(query_embedding, top_k)
    retrieved_text = [snippets[idx] for idx in indices[0]]
    scores = [1 / (1 + d) if d > 0 else 1.0 for d in distances[0]]
    return list(zip(retrieved_text, scores))

# Call Groq LLaMA3
def call_groq(query: str, context: str = None):
    if context:
        prompt = f"""You are a medical expert. Use the context below to answer the question.
If the answer is not found in the context, answer generically from your knowledge.

Context:
{context}

Question: {query}

Answer:"""
    else:
        prompt = f"""You are a medical expert. Answer the following medical question:

Question: {query}
Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()

# Combine RAG + Fallback
def generate_response(query: str, top_k: int = 5, min_relevance: float = 0.2):
    results = retrieve_relevant_text(query, top_k=top_k)
    relevant = [text for text, score in results if score >= min_relevance]
    context = "\n".join(relevant)
    used_rag = bool(context.strip())

    if used_rag:
        print("✅ Using RAG context for grounding")
    else:
        print("⚠️ No relevant RAG context. Falling back to Groq alone.")

    answer = call_groq(query, context=context if used_rag else None)
    return answer, used_rag



@app.get("/")
def root():
    return {
        "service": "Sentinel RAG Service",
        "status": "running",
        "endpoints": ["/healthcheck", "/query"]
    }

@app.get("/healthcheck")
def healthcheck():
    return {"status": "ok", "snippets_loaded": len(snippets)}

@app.post("/query")
def post_answer(request: QueryRequest):
    try:
        answer, used_rag = generate_response(
            query=request.query,
            top_k=request.top_k,
            min_relevance=request.min_relevance
        )
        return {
            "query": request.query,
            "answer": answer,
            "used_rag": used_rag,
            "snippets_searched": request.top_k
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/query")
def get_answer(query: str):
    try:
        answer, used_rag = generate_response(query)
        return {
            "query": query,
            "answer": answer,
            "used_rag": used_rag
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
