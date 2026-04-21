import json
import faiss
import numpy as np
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import anthropic  # pip install anthropic

# Initialize FastAPI
app = FastAPI()

# Load Data
with open("12B1_golden.json", "r", encoding="utf-8") as file:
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

# Claude API
CLAUDE_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
claude_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)

# Retrieve Relevant Text (with scores)
def retrieve_relevant_text(query, top_k=3):
    query_embedding = np.array(embedding_model.encode([query])).astype('float32')
    distances, indices = index.search(query_embedding, top_k)
    retrieved_text = [snippets[idx] for idx in indices[0]]
    scores = [1 / (1 + d) if d > 0 else 1.0 for d in distances[0]]  # convert distances to relevance scores
    return list(zip(retrieved_text, scores))

# Call Claude API with or without context
def call_claude(query, context=None):
    if context:
        prompt = f"""You are a medical expert. Use the context below to answer the question. 
if not found in faiss , fetch generically"

Context:
{context}

Question: {query}

Answer:"""
    else:
        prompt = f"""You are a medical expert. Answer the following medical question:

Question: {query}
Answer:"""

    

    response = claude_client.messages.create(
        model="claude-3-7-sonnet-20250219",
        max_tokens=1024,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()
    
 
# Combine RAG + Fallback
def generate_response(query, min_relevance=0.2):
    results = retrieve_relevant_text(query, top_k=5)
    relevant = [text for text, score in results if score >= min_relevance]
    context = "\n".join(relevant)

    if context.strip():
        print("✅ Using RAG context for grounding")
        return call_claude(query, context=context)
    else:
        print("⚠️ No relevant RAG context. Falling back to Claude alone.")
        return call_claude(query)

# API Route to Get Answers
@app.get("/query/")
def get_answer(query: str):
    return {"query": query, "answer": generate_response(query)}

# Run with: uvicorn rag_api:app --reload


# Run API with: uvicorn rag_api:app --reload
